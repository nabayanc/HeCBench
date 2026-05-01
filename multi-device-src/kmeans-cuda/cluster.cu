//   Edited by: Shuai Che, David Tarjan, Sang-Ha Lee, University of Virginia

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <float.h>
#include <cuda.h>
#include <vector>
#include <algorithm>
#include "kmeans.h"

float min_rmse_ref = FLT_MAX;
extern double wtime(void);

namespace {
struct Shard {
  int begin;
  int end;
  int dev;
};

int get_env_int(const char* name, int fallback) {
  const char* value = getenv(name);
  if (!value || !*value) return fallback;
  return std::max(1, atoi(value));
}

std::vector<Shard> make_shards(int npoints, int tasks_total, int devs) {
  std::vector<Shard> shards;
  shards.reserve(tasks_total);
  int base = npoints / tasks_total;
  int rem = npoints % tasks_total;
  int begin = 0;
  for (int t = 0; t < tasks_total; ++t) {
    int count = base + (t < rem ? 1 : 0);
    int end = begin + count;
    if (count > 0) shards.push_back({begin, end, t % devs});
    begin = end;
  }
  return shards;
}
}  // namespace

__global__
void feature_transpose(float* feature_swap, const float* feature, const int nfeatures, const int npoints)
{
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < npoints) {
    for (int i = 0; i < nfeatures; i++)
      feature_swap[i * npoints + tid] = feature[tid * nfeatures + i];
  }
}

__global__
void find_membership_shard(const float* __restrict__ feature,
                           const float* __restrict__ cluster,
                           int* __restrict__ member,
                           const int nclusters,
                           const int nfeatures,
                           const int npoints,
                           const int begin,
                           const int count)
{
  int local_point = blockIdx.x * blockDim.x + threadIdx.x;
  if (local_point < count) {
    int point_id = begin + local_point;
    int index = 0;
    float min_dist = FLT_MAX;
    for (int i = 0; i < nclusters; i++) {
      float ans = 0.0f;
      for (int l = 0; l < nfeatures; l++) {
        float diff = feature[l * npoints + point_id] - cluster[i * nfeatures + l];
        ans += diff * diff;
      }
      if (ans < min_dist) {
        min_dist = ans;
        index = i;
      }
    }
    member[point_id] = index;
  }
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
            int nloops)
{
  int index = 0;
  int rmse;
  float delta;

  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  if (device_count <= 0) {
    fprintf(stderr, "No CUDA devices found for kmeans multi-device run\n");
    exit(1);
  }

  int requested_gpus = get_env_int("KMEANS_GPUS", device_count);
  int tasks_per_dev = get_env_int("KMEANS_TASKS_PER_DEV", 1);
  int devs = std::min(requested_gpus, device_count);
  int tasks_total = std::max(devs, devs * tasks_per_dev);
  auto shards = make_shards(npoints, tasks_total, devs);

  std::vector<std::vector<Shard>> shards_by_dev(devs);
  for (const auto& shard : shards) shards_by_dev[shard.dev].push_back(shard);

  int *membership = (int*) malloc(npoints * sizeof(int));
  int *membership_OCL = (int*) malloc(npoints * sizeof(int));

  struct DevBuf {
    float* d_feature = nullptr;
    float* d_feature_swap = nullptr;
    int* d_membership = nullptr;
    cudaStream_t stream = nullptr;
  };
  std::vector<DevBuf> bufs(devs);

  dim3 threads(BLOCK_SIZE);
  dim3 grids((npoints + BLOCK_SIZE - 1) / BLOCK_SIZE);

  for (int d = 0; d < devs; ++d) {
    cudaSetDevice(d);
    cudaStreamCreate(&bufs[d].stream);
    cudaMalloc((void**)&bufs[d].d_feature, npoints * nfeatures * sizeof(float));
    cudaMalloc((void**)&bufs[d].d_feature_swap, npoints * nfeatures * sizeof(float));
    cudaMalloc((void**)&bufs[d].d_membership, npoints * sizeof(int));
    cudaMemcpyAsync(bufs[d].d_feature, features[0], npoints * nfeatures * sizeof(float),
                    cudaMemcpyHostToDevice, bufs[d].stream);
    feature_transpose<<<grids, threads, 0, bufs[d].stream>>>(
        bufs[d].d_feature_swap, bufs[d].d_feature, nfeatures, npoints);
  }
  for (int d = 0; d < devs; ++d) {
    cudaSetDevice(d);
    cudaStreamSynchronize(bufs[d].stream);
  }

  for (int nclusters = min_nclusters; nclusters <= max_nclusters; nclusters++) {
    if (nclusters > npoints) break;

    float** clusters = (float**) malloc(nclusters * sizeof(float*));
    clusters[0] = (float*) malloc(nclusters * nfeatures * sizeof(float));
    for (int i = 1; i < nclusters; i++) clusters[i] = clusters[i - 1] + nfeatures;

    int* initial = (int*) malloc(npoints * sizeof(int));
    for (int i = 0; i < npoints; i++) initial[i] = i;
    int initial_points = npoints;

    std::vector<float*> d_clusters(devs, nullptr);
    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      cudaMalloc((void**)&d_clusters[d], nclusters * nfeatures * sizeof(float));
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

        for (int d = 0; d < devs; ++d) {
          cudaSetDevice(d);
          cudaMemcpyAsync(d_clusters[d], clusters[0], nclusters * nfeatures * sizeof(float),
                          cudaMemcpyHostToDevice, bufs[d].stream);
          for (const auto& shard : shards_by_dev[d]) {
            int count = shard.end - shard.begin;
            dim3 shard_grids((count + BLOCK_SIZE - 1) / BLOCK_SIZE);
            find_membership_shard<<<shard_grids, threads, 0, bufs[d].stream>>>(
                bufs[d].d_feature_swap, d_clusters[d], bufs[d].d_membership,
                nclusters, nfeatures, npoints, shard.begin, count);
          }
        }

        std::fill(membership_OCL, membership_OCL + npoints, -1);
        for (int d = 0; d < devs; ++d) {
          cudaSetDevice(d);
          cudaStreamSynchronize(bufs[d].stream);
          std::vector<int> tmp(npoints);
          cudaMemcpy(tmp.data(), bufs[d].d_membership, npoints * sizeof(int), cudaMemcpyDeviceToHost);
          for (const auto& shard : shards_by_dev[d]) {
            memcpy(membership_OCL + shard.begin, tmp.data() + shard.begin,
                   (shard.end - shard.begin) * sizeof(int));
          }
        }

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
      } while ((delta > threshold) && (loop++ < 500));

      free(new_centers[0]);
      free(new_centers);
      free(new_centers_len);

      if (isRMSE) {
        rmse = rms_err(features, nfeatures, npoints, clusters, nclusters);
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

    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      cudaFree(d_clusters[d]);
    }
    free(initial);
  }

  for (int d = 0; d < devs; ++d) {
    cudaSetDevice(d);
    cudaFree(bufs[d].d_feature);
    cudaFree(bufs[d].d_feature_swap);
    cudaFree(bufs[d].d_membership);
    cudaStreamDestroy(bufs[d].stream);
  }

  free(membership_OCL);
  free(membership);

  return index;
}
