//   Edited by: Shuai Che, David Tarjan, Sang-Ha Lee, University of Virginia

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <float.h>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <chrono>
#include "kmeans.h"

float min_rmse_ref = FLT_MAX;
extern double wtime(void);
static double g_kmeans_copy_time_s = 0.0;
static KMeansProfile g_kmeans_profile;

void kmeans_reset_copy_time_s(void) {
  g_kmeans_copy_time_s = 0.0;
  g_kmeans_profile = KMeansProfile{};
}

double kmeans_get_copy_time_s(void) { return g_kmeans_copy_time_s; }
const KMeansProfile *kmeans_get_profile(void) { return &g_kmeans_profile; }

namespace {
struct Shard {
  int begin;
  int end;
};

int get_env_int(const char* name, int fallback) {
  const char* value = getenv(name);
  if (!value || !*value) return fallback;
  return std::max(1, atoi(value));
}

bool env_enabled(const char* name) {
  const char* value = getenv(name);
  return value && *value && strcmp(value, "0") != 0;
}

sycl::queue make_queue() {
  const char* mode = getenv("USY_HECBENCH_QUEUE_MODE");
#ifdef KMEANS_USY_IRIS_TASKGRAPH
  if (mode && strcmp(mode, "in_order") == 0) {
    return sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}};
  }
  return sycl::queue{};
#else
  if (mode && strcmp(mode, "default") == 0) {
    return sycl::queue{};
  }
  return sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}};
#endif
}

double elapsed_s(std::chrono::steady_clock::time_point start,
                 std::chrono::steady_clock::time_point stop) {
  return std::chrono::duration<double>(stop - start).count();
}

std::vector<Shard> make_shards(int npoints, int tasks_total) {
  std::vector<Shard> shards;
  shards.reserve(tasks_total);
  int base = npoints / tasks_total;
  int rem = npoints % tasks_total;
  int begin = 0;
  for (int t = 0; t < tasks_total; ++t) {
    int count = base + (t < rem ? 1 : 0);
    int end = begin + count;
    if (count > 0) shards.push_back({begin, end});
    begin = end;
  }
  return shards;
}
}  // namespace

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
            int nloops)
{
  int index = 0;
  int rmse;
  float delta;

  int logical_groups = get_env_int("KMEANS_GPUS", 1);
  int tasks_per_dev = get_env_int("KMEANS_TASKS_PER_DEV", 1);
  int tasks_total = std::max(logical_groups, logical_groups * tasks_per_dev);
  auto shards = make_shards(npoints, tasks_total);
  const bool trace_splits = env_enabled("USY_HECBENCH_TRACE_SPLITS");
  const bool trace_phases = env_enabled("USY_HECBENCH_TRACE_PHASES");

  sycl::queue q = make_queue();

  if (trace_splits) {
    printf("K-means logical_groups=%d tasks_per_dev=%d tasks_total=%zu\n",
           logical_groups, tasks_per_dev, shards.size());
    for (size_t i = 0; i < shards.size(); ++i) {
      printf("K-means shard %zu: begin=%d end=%d count=%d\n",
             i, shards[i].begin, shards[i].end, shards[i].end - shards[i].begin);
    }
  }

  double phase_cluster_h2d_s = 0.0;
  double phase_submit_wait_s = 0.0;
  double phase_membership_d2h_s = 0.0;
  double phase_host_reduce_s = 0.0;

  int *membership = (int*) malloc(npoints * sizeof(int));
  int *membership_OCL = (int*) malloc(npoints * sizeof(int));

  float *d_feature = sycl::malloc_device<float>(npoints * nfeatures, q);
  auto profile_start = std::chrono::steady_clock::now();
  auto feature_copy_event = q.memcpy(d_feature, features[0], npoints * nfeatures * sizeof(float));
  feature_copy_event.wait();
  double elapsed = elapsed_s(profile_start, std::chrono::steady_clock::now());
  g_kmeans_profile.initial_feature_copy_s += elapsed;
  g_kmeans_copy_time_s += elapsed;
  float *d_feature_swap = sycl::malloc_device<float>(npoints * nfeatures, q);
  size_t global_work_size = npoints;
  size_t local_work_size = BLOCK_SIZE;
  if (global_work_size % local_work_size != 0)
    global_work_size = (global_work_size / local_work_size + 1) * local_work_size;
  sycl::range<1> gws(global_work_size);
  sycl::range<1> lws(local_work_size);

  profile_start = std::chrono::steady_clock::now();
  auto transpose_event = q.submit([&](sycl::handler& cgh) {
    cgh.depends_on(feature_copy_event);
    cgh.parallel_for<class kernel2>(
      sycl::nd_range<1>(gws, lws), [=](sycl::nd_item<1> item) {
        unsigned int tid = item.get_global_id(0);
        if (tid < (unsigned)npoints) {
          for (int i = 0; i < nfeatures; i++)
            d_feature_swap[i * npoints + tid] = d_feature[tid * nfeatures + i];
        }
      });
  });
  transpose_event.wait();
  g_kmeans_profile.feature_transpose_s +=
      elapsed_s(profile_start, std::chrono::steady_clock::now());
  g_kmeans_profile.feature_transpose_launches++;

  for (int nclusters = min_nclusters; nclusters <= max_nclusters; nclusters++) {
    if (nclusters > npoints) break;

    float** clusters = (float**) malloc(nclusters * sizeof(float*));
    clusters[0] = (float*) malloc(nclusters * nfeatures * sizeof(float));
    for (int i = 1; i < nclusters; i++) clusters[i] = clusters[i - 1] + nfeatures;

    int* initial = (int*) malloc(npoints * sizeof(int));
    for (int i = 0; i < npoints; i++) initial[i] = i;
    int initial_points = npoints;

    int *d_membership = sycl::malloc_device<int>(npoints, q);
    if (!d_membership) {
      throw std::runtime_error("malloc_device failed");
    }

    for (int lp = 0; lp < nloops; lp++) {
      int n = 0;
      for (int i = 0; i < nclusters && initial_points >= 0; i++) {
        for (int j = 0; j < nfeatures; j++)
          clusters[i][j] = features[initial[n]][j];
        int temp = initial[n];
        initial[n] = initial[initial_points - 1];
        initial[initial_points - 1] = temp;
        initial_points--;
        n++;
      }

      for (int i = 0; i < npoints; i++) membership[i] = -1;

      int* new_centers_len = (int*) calloc(nclusters, sizeof(int));
      float** new_centers = (float**) malloc(nclusters * sizeof(float*));
      new_centers[0] = (float*) calloc(nclusters * nfeatures, sizeof(float));
      for (int i = 1; i < nclusters; i++) new_centers[i] = new_centers[i - 1] + nfeatures;

      int loop = 0;
      do {
        delta = 0.0f;

        auto phase_start = std::chrono::steady_clock::now();
        float *d_clusters = sycl::malloc_device<float>(nclusters * nfeatures, q);
        if (!d_clusters) {
          throw std::runtime_error("malloc_device failed");
        }
        auto cluster_copy_event = q.memcpy(d_clusters, clusters[0], nclusters * nfeatures * sizeof(float));
        cluster_copy_event.wait();
        elapsed = elapsed_s(phase_start, std::chrono::steady_clock::now());
        phase_cluster_h2d_s += elapsed;
        g_kmeans_profile.cluster_copy_s += elapsed;
        g_kmeans_profile.cluster_copies++;
        g_kmeans_copy_time_s += elapsed;

        phase_start = std::chrono::steady_clock::now();
        std::vector<sycl::event> membership_events;
        membership_events.reserve(shards.size());
        for (size_t shard_index = 0; shard_index < shards.size(); ++shard_index) {
          const auto& shard = shards[shard_index];
          int begin = shard.begin;
          int count = shard.end - shard.begin;
          size_t shard_gws = count;
          if (shard_gws % local_work_size != 0)
            shard_gws = (shard_gws / local_work_size + 1) * local_work_size;
          sycl::range<1> shard_range(shard_gws);
          auto membership_event = q.submit([&](sycl::handler& cgh) {
            cgh.depends_on(cluster_copy_event);
            cgh.parallel_for<class find_membership_shard>(
              sycl::nd_range<1>(shard_range, lws), [=](sycl::nd_item<1> item) {
                unsigned int local_point = item.get_global_id(0);
                if (local_point < (unsigned)count) {
                  int point_id = begin + (int)local_point;
                  int index = 0;
                  float min_dist = FLT_MAX;
                  for (int i = 0; i < nclusters; i++) {
                    float ans = 0.0f;
                    for (int l = 0; l < nfeatures; l++) {
                      float diff = d_feature_swap[l * npoints + point_id] - d_clusters[i * nfeatures + l];
                      ans += diff * diff;
                    }
                    if (ans < min_dist) {
                      min_dist = ans;
                      index = i;
                    }
                  }
                  d_membership[point_id] = index;
                }
              });
          });
          membership_events.push_back(membership_event);
          g_kmeans_profile.membership_kernel_launches++;
        }
        for (auto& event : membership_events) event.wait();
        elapsed = elapsed_s(phase_start, std::chrono::steady_clock::now());
        phase_submit_wait_s += elapsed;
        g_kmeans_profile.membership_kernel_s += elapsed;

        phase_start = std::chrono::steady_clock::now();
        auto membership_copy_event = q.submit([&](sycl::handler& cgh) {
          for (auto& event : membership_events) cgh.depends_on(event);
          cgh.memcpy(membership_OCL, d_membership, npoints * sizeof(int));
        });
        membership_copy_event.wait();
        sycl::free(d_clusters, q);
        elapsed = elapsed_s(phase_start, std::chrono::steady_clock::now());
        phase_membership_d2h_s += elapsed;
        g_kmeans_profile.membership_copy_s += elapsed;
        g_kmeans_profile.membership_copies++;
        g_kmeans_copy_time_s += elapsed;

        phase_start = std::chrono::steady_clock::now();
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
        elapsed = elapsed_s(phase_start, std::chrono::steady_clock::now());
        phase_host_reduce_s += elapsed;
        g_kmeans_profile.host_update_s += elapsed;

        for (int i = 0; i < nclusters; i++) {
          for (int j = 0; j < nfeatures; j++) {
            if (new_centers_len[i] > 0)
              clusters[i][j] = new_centers[i][j] / new_centers_len[i];
            new_centers[i][j] = 0.0f;
          }
          new_centers_len[i] = 0;
        }
      } while ((delta > threshold) && (loop++ < 500));

      free(new_centers[0]);
      free(new_centers);
      free(new_centers_len);

      if (isRMSE) {
        profile_start = std::chrono::steady_clock::now();
        rmse = rms_err(features, nfeatures, npoints, clusters, nclusters);
        g_kmeans_profile.rmse_s +=
            elapsed_s(profile_start, std::chrono::steady_clock::now());
        if (rmse < min_rmse_ref) {
          min_rmse_ref = rmse;
          *min_rmse = min_rmse_ref;
          *best_nclusters = nclusters;
          index = lp;
        }
      }
    }

    if (*cluster_centres) {
      free((*cluster_centres)[0]);
      free(*cluster_centres);
    }
    *cluster_centres = clusters;

    sycl::free(d_membership, q);
    free(initial);
  }

  sycl::free(d_feature, q);
  sycl::free(d_feature_swap, q);
  free(membership_OCL);
  free(membership);

  if (trace_phases) {
    printf("K-means phase timing: cluster_h2d_s=%f submit_wait_s=%f membership_d2h_s=%f host_reduce_s=%f\n",
           phase_cluster_h2d_s, phase_submit_wait_s, phase_membership_d2h_s, phase_host_reduce_s);
  }

  return index;
}
