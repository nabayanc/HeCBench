// Manual mixed-backend K-means: CUDA computes one point shard, HIP computes the
// other shard, and the host explicitly merges memberships and centroid updates.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <float.h>
#include <math.h>
#include "kmeans.h"

float min_rmse_ref = FLT_MAX;
extern double wtime(void);
static double g_kmeans_copy_time_s = 0.0;
static KMeansProfile g_kmeans_profile;

extern "C" void kmeans_cuda_feature_transpose(float *, const float *, int, int, int);
extern "C" void kmeans_cuda_find_membership(const float *, const float *, int *, int, int, int, int);
extern "C" void kmeans_hip_feature_transpose(float *, const float *, int, int, int);
extern "C" void kmeans_hip_find_membership(const float *, const float *, int *, int, int, int, int);
extern "C" float *kmeans_cuda_malloc_float(size_t);
extern "C" int *kmeans_cuda_malloc_int(size_t);
extern "C" void kmeans_cuda_free(void *);
extern "C" void kmeans_cuda_copy_h2d_float(float *, const float *, size_t);
extern "C" void kmeans_cuda_copy_d2h_int(int *, const int *, size_t);
extern "C" void kmeans_cuda_sync(void);
extern "C" float *kmeans_hip_malloc_float(size_t);
extern "C" int *kmeans_hip_malloc_int(size_t);
extern "C" void kmeans_hip_free(void *);
extern "C" void kmeans_hip_copy_h2d_float(float *, const float *, size_t);
extern "C" void kmeans_hip_copy_d2h_int(int *, const int *, size_t);
extern "C" void kmeans_hip_sync(void);

void kmeans_reset_copy_time_s(void) {
  g_kmeans_copy_time_s = 0.0;
  g_kmeans_profile = KMeansProfile{};
}

double kmeans_get_copy_time_s(void) { return g_kmeans_copy_time_s; }
const KMeansProfile *kmeans_get_profile(void) { return &g_kmeans_profile; }

struct Shard {
  int begin = 0;
  int count = 0;
  float *d_feature = nullptr;
  float *d_feature_swap = nullptr;
  float *d_clusters = nullptr;
  int *d_membership = nullptr;
};

static void allocate_cuda_shard(Shard &s, float *features, int nfeatures) {
  s.d_feature = kmeans_cuda_malloc_float(s.count * nfeatures);
  s.d_feature_swap = kmeans_cuda_malloc_float(s.count * nfeatures);
  s.d_membership = kmeans_cuda_malloc_int(s.count);
  auto copy_started = std::chrono::steady_clock::now();
  kmeans_cuda_copy_h2d_float(s.d_feature, features + s.begin * nfeatures, s.count * nfeatures);
  const double elapsed = kmeans_elapsed_s(copy_started);
  g_kmeans_copy_time_s += elapsed;
  g_kmeans_profile.initial_feature_copy_s += elapsed;
}

static void allocate_hip_shard(Shard &s, float *features, int nfeatures) {
  s.d_feature = kmeans_hip_malloc_float(s.count * nfeatures);
  s.d_feature_swap = kmeans_hip_malloc_float(s.count * nfeatures);
  s.d_membership = kmeans_hip_malloc_int(s.count);
  auto copy_started = std::chrono::steady_clock::now();
  kmeans_hip_copy_h2d_float(s.d_feature, features + s.begin * nfeatures, s.count * nfeatures);
  const double elapsed = kmeans_elapsed_s(copy_started);
  g_kmeans_copy_time_s += elapsed;
  g_kmeans_profile.initial_feature_copy_s += elapsed;
}

static void free_cuda_shard(Shard &s) {
  kmeans_cuda_free(s.d_feature);
  kmeans_cuda_free(s.d_feature_swap);
  kmeans_cuda_free(s.d_membership);
}

static void free_hip_shard(Shard &s) {
  kmeans_hip_free(s.d_feature);
  kmeans_hip_free(s.d_feature_swap);
  kmeans_hip_free(s.d_membership);
}

int cluster(int npoints,
            int nfeatures,
            float **features,
            int min_nclusters,
            int max_nclusters,
            float threshold,
            int *best_nclusters,
            float ***cluster_centres,
            float *min_rmse,
            int isRMSE,
            int nloops) {
  int index = 0;
  int rmse;
  float delta;

  int *membership = (int *)std::malloc(npoints * sizeof(int));
  int *membership_OCL = (int *)std::malloc(npoints * sizeof(int));
  if (!membership || !membership_OCL) {
    std::fprintf(stderr, "K-means manual CUDA+HIP membership allocation failed\n");
    std::exit(1);
  }

  Shard cuda_shard;
  cuda_shard.begin = 0;
  cuda_shard.count = npoints / 2;
  Shard hip_shard;
  hip_shard.begin = cuda_shard.count;
  hip_shard.count = npoints - cuda_shard.count;
  std::printf("Manual CUDA+HIP source split: cuda_points=%d hip_points=%d\n",
              cuda_shard.count, hip_shard.count);

  allocate_cuda_shard(cuda_shard, features[0], nfeatures);
  allocate_hip_shard(hip_shard, features[0], nfeatures);

  {
    auto kernel_started = std::chrono::steady_clock::now();
    kmeans_cuda_feature_transpose(cuda_shard.d_feature_swap, cuda_shard.d_feature,
                                  nfeatures, cuda_shard.count, BLOCK_SIZE);
    kmeans_hip_feature_transpose(hip_shard.d_feature_swap, hip_shard.d_feature,
                                 nfeatures, hip_shard.count, BLOCK_SIZE);
    kmeans_cuda_sync();
    kmeans_hip_sync();
    g_kmeans_profile.feature_transpose_s += kmeans_elapsed_s(kernel_started);
    g_kmeans_profile.feature_transpose_launches += 2;
  }

  for (int nclusters = min_nclusters; nclusters <= max_nclusters; nclusters++) {
    if (nclusters > npoints) break;

    float **clusters = (float **)std::malloc(nclusters * sizeof(float *));
    clusters[0] = (float *)std::malloc(nclusters * nfeatures * sizeof(float));
    for (int i = 1; i < nclusters; i++) clusters[i] = clusters[i - 1] + nfeatures;

    int *initial = (int *)std::malloc(npoints * sizeof(int));
    for (int i = 0; i < npoints; i++) initial[i] = i;
    int initial_points = npoints;

    cuda_shard.d_clusters = kmeans_cuda_malloc_float(nclusters * nfeatures);
    hip_shard.d_clusters = kmeans_hip_malloc_float(nclusters * nfeatures);

    for (int lp = 0; lp < nloops; lp++) {
      int n = 0;
      for (int i = 0; i < nclusters && initial_points >= 0; i++) {
        for (int j = 0; j < nfeatures; j++) clusters[i][j] = features[initial[n]][j];
        int temp = initial[n];
        initial[n] = initial[initial_points - 1];
        initial[initial_points - 1] = temp;
        initial_points--;
        n++;
      }

      for (int i = 0; i < npoints; i++) membership[i] = -1;
      int *new_centers_len = (int *)std::calloc(nclusters, sizeof(int));
      float **new_centers = (float **)std::malloc(nclusters * sizeof(float *));
      new_centers[0] = (float *)std::calloc(nclusters * nfeatures, sizeof(float));
      for (int i = 1; i < nclusters; i++) new_centers[i] = new_centers[i - 1] + nfeatures;

      int loop = 0;
      do {
        delta = 0.0f;

        {
          auto copy_started = std::chrono::steady_clock::now();
          kmeans_cuda_copy_h2d_float(cuda_shard.d_clusters, clusters[0], nclusters * nfeatures);
          kmeans_hip_copy_h2d_float(hip_shard.d_clusters, clusters[0], nclusters * nfeatures);
          const double elapsed = kmeans_elapsed_s(copy_started);
          g_kmeans_copy_time_s += elapsed;
          g_kmeans_profile.cluster_copy_s += elapsed;
          g_kmeans_profile.cluster_copies += 2;
        }

        {
          auto kernel_started = std::chrono::steady_clock::now();
          kmeans_cuda_find_membership(cuda_shard.d_feature_swap, cuda_shard.d_clusters,
                                      cuda_shard.d_membership, nclusters, nfeatures,
                                      cuda_shard.count, BLOCK_SIZE);
          kmeans_hip_find_membership(hip_shard.d_feature_swap, hip_shard.d_clusters,
                                     hip_shard.d_membership, nclusters, nfeatures,
                                     hip_shard.count, BLOCK_SIZE);
          kmeans_cuda_sync();
          kmeans_hip_sync();
          g_kmeans_profile.membership_kernel_s += kmeans_elapsed_s(kernel_started);
          g_kmeans_profile.membership_kernel_launches += 2;
        }

        {
          auto copy_started = std::chrono::steady_clock::now();
          kmeans_cuda_copy_d2h_int(membership_OCL + cuda_shard.begin, cuda_shard.d_membership,
                                   cuda_shard.count);
          kmeans_hip_copy_d2h_int(membership_OCL + hip_shard.begin, hip_shard.d_membership,
                                  hip_shard.count);
          const double elapsed = kmeans_elapsed_s(copy_started);
          g_kmeans_copy_time_s += elapsed;
          g_kmeans_profile.membership_copy_s += elapsed;
          g_kmeans_profile.membership_copies += 2;
        }

        {
          auto host_started = std::chrono::steady_clock::now();
          for (int i = 0; i < npoints; i++) {
            int cluster_id = membership_OCL[i];
            new_centers_len[cluster_id]++;
            if (membership_OCL[i] != membership[i]) {
              delta++;
              membership[i] = membership_OCL[i];
            }
            for (int j = 0; j < nfeatures; j++) {
              new_centers[cluster_id][j] += features[i][j];
            }
          }

          for (int i = 0; i < nclusters; i++) {
            for (int j = 0; j < nfeatures; j++) {
              if (new_centers_len[i] > 0)
                clusters[i][j] = new_centers[i][j] / new_centers_len[i];
              new_centers[i][j] = 0.0f;
            }
            new_centers_len[i] = 0;
          }
          g_kmeans_profile.host_update_s += kmeans_elapsed_s(host_started);
        }
      } while ((delta > threshold) && (loop++ < 500));

      std::free(new_centers[0]);
      std::free(new_centers);
      std::free(new_centers_len);

      if (isRMSE) {
        auto rmse_started = std::chrono::steady_clock::now();
        rmse = rms_err(features, nfeatures, npoints, clusters, nclusters);
        g_kmeans_profile.rmse_s += kmeans_elapsed_s(rmse_started);
        if (rmse < min_rmse_ref) {
          min_rmse_ref = rmse;
          *min_rmse = min_rmse_ref;
          *best_nclusters = nclusters;
          index = lp;
        }
      }
    }

    if (*cluster_centres) {
      std::free((*cluster_centres)[0]);
      std::free(*cluster_centres);
    }
    *cluster_centres = clusters;

    kmeans_cuda_free(cuda_shard.d_clusters);
    cuda_shard.d_clusters = nullptr;
    kmeans_hip_free(hip_shard.d_clusters);
    hip_shard.d_clusters = nullptr;
    std::free(initial);
  }

  free_cuda_shard(cuda_shard);
  free_hip_shard(hip_shard);
  std::free(membership_OCL);
  std::free(membership);
  return index;
}
