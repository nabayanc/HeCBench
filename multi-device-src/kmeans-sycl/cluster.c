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

  std::vector<sycl::device> gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (gpus.empty()) throw std::runtime_error("No SYCL GPU devices found.");

  int requested_gpus = get_env_int("KMEANS_GPUS", (int)gpus.size());
  int tasks_per_dev = get_env_int("KMEANS_TASKS_PER_DEV", 1);
  int devs = std::min(requested_gpus, (int)gpus.size());
  int tasks_total = std::max(devs, devs * tasks_per_dev);
  auto shards = make_shards(npoints, tasks_total, devs);

  std::vector<std::vector<Shard>> shards_by_dev(devs);
  for (const auto& shard : shards) shards_by_dev[shard.dev].push_back(shard);

  std::vector<sycl::queue> queues;
  queues.reserve(devs);
  for (int d = 0; d < devs; ++d) {
    queues.emplace_back(gpus[d], sycl::property_list{sycl::property::queue::in_order{}});
  }

  int *membership = (int*) malloc(npoints * sizeof(int));
  int *membership_OCL = (int*) malloc(npoints * sizeof(int));

  struct DevBuf {
    float* d_feature = nullptr;
    float* d_feature_swap = nullptr;
    int* d_membership = nullptr;
  };
  std::vector<DevBuf> bufs(devs);

  size_t global_work_size = npoints;
  size_t local_work_size = BLOCK_SIZE;
  if (global_work_size % local_work_size != 0)
    global_work_size = (global_work_size / local_work_size + 1) * local_work_size;
  sycl::range<1> gws(global_work_size);
  sycl::range<1> lws(local_work_size);

  for (int d = 0; d < devs; ++d) {
    auto& q = queues[d];
    bufs[d].d_feature = sycl::malloc_device<float>(npoints * nfeatures, q);
    bufs[d].d_feature_swap = sycl::malloc_device<float>(npoints * nfeatures, q);
    bufs[d].d_membership = sycl::malloc_device<int>(npoints, q);
    q.memcpy(bufs[d].d_feature, features[0], npoints * nfeatures * sizeof(float));
    q.submit([&](sycl::handler& cgh) {
      float* d_feature = bufs[d].d_feature;
      float* d_feature_swap = bufs[d].d_feature_swap;
      cgh.parallel_for<class kernel2>(
        sycl::nd_range<1>(gws, lws), [=](sycl::nd_item<1> item) {
          unsigned int tid = item.get_global_id(0);
          if (tid < (unsigned)npoints) {
            for (int i = 0; i < nfeatures; i++)
              d_feature_swap[i * npoints + tid] = d_feature[tid * nfeatures + i];
          }
        });
    });
  }
  for (int d = 0; d < devs; ++d) queues[d].wait();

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
      d_clusters[d] = sycl::malloc_device<float>(nclusters * nfeatures, queues[d]);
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
          queues[d].memcpy(d_clusters[d], clusters[0], nclusters * nfeatures * sizeof(float));
          for (const auto& shard : shards_by_dev[d]) {
            int begin = shard.begin;
            int count = shard.end - shard.begin;
            size_t shard_gws = count;
            if (shard_gws % local_work_size != 0)
              shard_gws = (shard_gws / local_work_size + 1) * local_work_size;
            sycl::range<1> shard_range(shard_gws);
            queues[d].submit([&](sycl::handler& cgh) {
              float* d_feature_swap = bufs[d].d_feature_swap;
              int* d_membership = bufs[d].d_membership;
              float* d_cluster = d_clusters[d];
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
                        float diff = d_feature_swap[l * npoints + point_id] - d_cluster[i * nfeatures + l];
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
          }
        }

        std::fill(membership_OCL, membership_OCL + npoints, -1);
        for (int d = 0; d < devs; ++d) {
          queues[d].wait();
          std::vector<int> tmp(npoints);
          queues[d].memcpy(tmp.data(), bufs[d].d_membership, npoints * sizeof(int)).wait();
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
      sycl::free(d_clusters[d], queues[d]);
    }
    free(initial);
  }

  for (int d = 0; d < devs; ++d) {
    sycl::free(bufs[d].d_feature, queues[d]);
    sycl::free(bufs[d].d_feature_swap, queues[d]);
    sycl::free(bufs[d].d_membership, queues[d]);
  }
  free(membership_OCL);
  free(membership);

  return index;
}
