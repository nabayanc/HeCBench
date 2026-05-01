#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <hip/hip_runtime.h>

static void check_hip(hipError_t rc, const char *what) {
  if (rc != hipSuccess) {
    fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(rc));
    exit(1);
  }
}

extern "C" float *kmeans_hip_malloc_float(size_t count) {
  float *ptr = nullptr;
  check_hip(hipSetDevice(0), "hipSetDevice malloc float");
  check_hip(hipMalloc((void **)&ptr, count * sizeof(float)), "hipMalloc float");
  return ptr;
}

extern "C" int *kmeans_hip_malloc_int(size_t count) {
  int *ptr = nullptr;
  check_hip(hipSetDevice(0), "hipSetDevice malloc int");
  check_hip(hipMalloc((void **)&ptr, count * sizeof(int)), "hipMalloc int");
  return ptr;
}

extern "C" void kmeans_hip_free(void *ptr) {
  if (!ptr) return;
  check_hip(hipSetDevice(0), "hipSetDevice free");
  check_hip(hipFree(ptr), "hipFree");
}

extern "C" void kmeans_hip_copy_h2d_float(float *dst, const float *src, size_t count) {
  check_hip(hipSetDevice(0), "hipSetDevice copy h2d float");
  check_hip(hipMemcpy(dst, src, count * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy h2d float");
}

extern "C" void kmeans_hip_copy_d2h_int(int *dst, const int *src, size_t count) {
  check_hip(hipSetDevice(0), "hipSetDevice copy d2h int");
  check_hip(hipMemcpy(dst, src, count * sizeof(int), hipMemcpyDeviceToHost), "hipMemcpy d2h int");
}

extern "C" void kmeans_hip_sync(void) {
  check_hip(hipSetDevice(0), "hipSetDevice sync");
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize");
}

__global__
void hip_feature_transpose_kernel(float *feature_swap,
                                  const float *feature,
                                  int nfeatures,
                                  int npoints) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < npoints) {
    for (int i = 0; i < nfeatures; i++) {
      feature_swap[i * npoints + tid] = feature[tid * nfeatures + i];
    }
  }
}

__global__
void hip_find_membership_kernel(const float *__restrict__ feature,
                                const float *__restrict__ cluster,
                                int *__restrict__ member,
                                int nclusters,
                                int nfeatures,
                                int npoints) {
  int point_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (point_id < npoints) {
    int index = 0;
    float min_dist = FLT_MAX;
    for (int i = 0; i < nclusters; i++) {
      float ans = 0.0f;
      for (int l = 0; l < nfeatures; l++) {
        const float diff = feature[l * npoints + point_id] - cluster[i * nfeatures + l];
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

extern "C" void kmeans_hip_feature_transpose(float *feature_swap,
                                             const float *feature,
                                             int nfeatures,
                                             int npoints,
                                             int block_size) {
  dim3 threads(block_size);
  dim3 grids((npoints + block_size - 1) / block_size);
  check_hip(hipSetDevice(0), "hipSetDevice feature transpose");
  hipLaunchKernelGGL(hip_feature_transpose_kernel, grids, threads, 0, 0,
                     feature_swap, feature, nfeatures, npoints);
  check_hip(hipGetLastError(), "hip feature transpose launch");
}

extern "C" void kmeans_hip_find_membership(const float *feature,
                                           const float *cluster,
                                           int *member,
                                           int nclusters,
                                           int nfeatures,
                                           int npoints,
                                           int block_size) {
  dim3 threads(block_size);
  dim3 grids((npoints + block_size - 1) / block_size);
  check_hip(hipSetDevice(0), "hipSetDevice membership");
  hipLaunchKernelGGL(hip_find_membership_kernel, grids, threads, 0, 0,
                     feature, cluster, member, nclusters, nfeatures, npoints);
  check_hip(hipGetLastError(), "hip membership launch");
}
