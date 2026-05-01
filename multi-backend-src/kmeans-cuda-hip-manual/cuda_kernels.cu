#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

static void check_cuda(cudaError_t rc, const char *what) {
  if (rc != cudaSuccess) {
    fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(rc));
    exit(1);
  }
}

extern "C" float *kmeans_cuda_malloc_float(size_t count) {
  float *ptr = nullptr;
  check_cuda(cudaSetDevice(0), "cudaSetDevice malloc float");
  check_cuda(cudaMalloc((void **)&ptr, count * sizeof(float)), "cudaMalloc float");
  return ptr;
}

extern "C" int *kmeans_cuda_malloc_int(size_t count) {
  int *ptr = nullptr;
  check_cuda(cudaSetDevice(0), "cudaSetDevice malloc int");
  check_cuda(cudaMalloc((void **)&ptr, count * sizeof(int)), "cudaMalloc int");
  return ptr;
}

extern "C" void kmeans_cuda_free(void *ptr) {
  if (!ptr) return;
  check_cuda(cudaSetDevice(0), "cudaSetDevice free");
  check_cuda(cudaFree(ptr), "cudaFree");
}

extern "C" void kmeans_cuda_copy_h2d_float(float *dst, const float *src, size_t count) {
  check_cuda(cudaSetDevice(0), "cudaSetDevice copy h2d float");
  check_cuda(cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy h2d float");
}

extern "C" void kmeans_cuda_copy_d2h_int(int *dst, const int *src, size_t count) {
  check_cuda(cudaSetDevice(0), "cudaSetDevice copy d2h int");
  check_cuda(cudaMemcpy(dst, src, count * sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy d2h int");
}

extern "C" void kmeans_cuda_sync(void) {
  check_cuda(cudaSetDevice(0), "cudaSetDevice sync");
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

__global__
void cuda_feature_transpose_kernel(float *feature_swap,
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
void cuda_find_membership_kernel(const float *__restrict__ feature,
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

extern "C" void kmeans_cuda_feature_transpose(float *feature_swap,
                                              const float *feature,
                                              int nfeatures,
                                              int npoints,
                                              int block_size) {
  dim3 threads(block_size);
  dim3 grids((npoints + block_size - 1) / block_size);
  check_cuda(cudaSetDevice(0), "cudaSetDevice feature transpose");
  cuda_feature_transpose_kernel<<<grids, threads>>>(feature_swap, feature, nfeatures, npoints);
  check_cuda(cudaGetLastError(), "cuda feature transpose launch");
}

extern "C" void kmeans_cuda_find_membership(const float *feature,
                                            const float *cluster,
                                            int *member,
                                            int nclusters,
                                            int nfeatures,
                                            int npoints,
                                            int block_size) {
  dim3 threads(block_size);
  dim3 grids((npoints + block_size - 1) / block_size);
  check_cuda(cudaSetDevice(0), "cudaSetDevice membership");
  cuda_find_membership_kernel<<<grids, threads>>>(feature, cluster, member, nclusters, nfeatures, npoints);
  check_cuda(cudaGetLastError(), "cuda membership launch");
}
