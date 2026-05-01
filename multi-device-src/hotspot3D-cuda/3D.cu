#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <stdexcept>
#include <vector>

#include "3D_helper.h"

#define TOL      (0.001)
#define STR_SIZE (256)
#define MAX_PD   (3.0e6)

/* required precision in degrees  */
#define PRECISION    0.001
#define SPEC_HEAT_SI 1.75e6
#define K_SI         100

/* capacitance fitting factor  */
#define FACTOR_CHIP  0.5

#define WG_SIZE_X (64)
#define WG_SIZE_Y (4)
float t_chip      = 0.0005;
float chip_height = 0.016;
float chip_width  = 0.016;
float amb_temp    = 80.0;

struct Slab {
  int begin_row;
  int owned_rows;
  int halo_top;
  int halo_bottom;
  int local_rows;
  int device;
};

struct TaskCtx {
  Slab slab;
  cudaStream_t stream;
  float *temp_curr;
  float *temp_next;
  float *power;
};

static size_t slab_elems(const Slab &slab, int num_cols, int layers) {
  return static_cast<size_t>(slab.local_rows) * num_cols * layers;
}

static int get_env_int(const char *name, int fallback) {
  if (const char *value = std::getenv(name)) {
    char *end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end != value && *end == '\0' && parsed > 0) return static_cast<int>(parsed);
  }
  return fallback;
}

static std::vector<Slab> make_slabs(int num_rows, int tasks_total, int devs) {
  tasks_total = std::max(1, std::min(tasks_total, num_rows));
  std::vector<Slab> slabs;
  slabs.reserve(tasks_total);

  const int base = num_rows / tasks_total;
  const int rem = num_rows % tasks_total;
  int row = 0;
  for (int t = 0; t < tasks_total; ++t) {
    const int owned_rows = base + (t < rem ? 1 : 0);
    const int halo_top = row > 0 ? 1 : 0;
    const int halo_bottom = (row + owned_rows) < num_rows ? 1 : 0;
    slabs.push_back({row, owned_rows, halo_top, halo_bottom, owned_rows + halo_top + halo_bottom, t % devs});
    row += owned_rows;
  }
  return slabs;
}

static void copy_rows_h2d(float *dst, const float *src, int local_rows, int num_rows, int num_cols,
                          int layers, int dst_row, int src_row, int rows, cudaStream_t stream) {
  const size_t row_bytes = static_cast<size_t>(rows) * num_cols * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    cudaMemcpyAsync(dst + z * local_rows * num_cols + dst_row * num_cols,
                    src + z * num_rows * num_cols + src_row * num_cols,
                    row_bytes, cudaMemcpyHostToDevice, stream);
  }
}

static void copy_rows_d2h(float *dst, const float *src, int num_rows, int local_rows, int num_cols,
                          int layers, int dst_row, int src_row, int rows, cudaStream_t stream) {
  const size_t row_bytes = static_cast<size_t>(rows) * num_cols * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    cudaMemcpyAsync(dst + z * num_rows * num_cols + dst_row * num_cols,
                    src + z * local_rows * num_cols + src_row * num_cols,
                    row_bytes, cudaMemcpyDeviceToHost, stream);
  }
}

static void copy_boundary_d2h(float *dst, const float *src, int local_rows, int num_cols,
                              int layers, int src_row, cudaStream_t stream) {
  const size_t row_bytes = static_cast<size_t>(num_cols) * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    cudaMemcpyAsync(dst + z * num_cols,
                    src + z * local_rows * num_cols + src_row * num_cols,
                    row_bytes, cudaMemcpyDeviceToHost, stream);
  }
}

static void copy_boundary_h2d(float *dst, const float *src, int local_rows, int num_cols,
                              int layers, int dst_row, cudaStream_t stream) {
  const size_t row_bytes = static_cast<size_t>(num_cols) * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    cudaMemcpyAsync(dst + z * local_rows * num_cols + dst_row * num_cols,
                    src + z * num_cols,
                    row_bytes, cudaMemcpyHostToDevice, stream);
  }
}

void usage(int argc, char **argv)
{
  fprintf(stderr, "Usage: %s <rows/cols> <layers> <iterations> <powerFile> <tempFile> <outputFile>\n", argv[0]);
  fprintf(stderr, "\t<rows/cols>  - number of rows/cols in the grid (positive integer)\n");
  fprintf(stderr, "\t<layers>  - number of layers in the grid (positive integer)\n");
  fprintf(stderr, "\t<iteration> - number of iterations\n");
  fprintf(stderr, "\t<powerFile>  - name of the file containing the initial power values of each cell\n");
  fprintf(stderr, "\t<tempFile>  - name of the file containing the initial temperature values of each cell\n");
  fprintf(stderr, "\t<outputFile - output file\n");
  exit(1);
}

__global__ void hotspot3d_slab(
    const float *__restrict__ tIn,
    const float *__restrict__ pIn,
    float *__restrict__ tOut,
    int numCols,
    int localRows,
    int layers,
    int haloTop,
    int ownedRows,
    float ce,
    float cw,
    float cn,
    float cs,
    float ct,
    float cb,
    float cc,
    float stepDivCap,
    float ambient_temp)
{
  const int col = blockDim.x * blockIdx.x + threadIdx.x;
  const int owned_row = blockDim.y * blockIdx.y + threadIdx.y;
  if (col >= numCols || owned_row >= ownedRows) return;

  const int local_row = haloTop + owned_row;
  int c = col + local_row * numCols;
  const int plane = localRows * numCols;
  int W = (col == 0) ? c : c - 1;
  int E = (col == numCols - 1) ? c : c + 1;
  int N = (local_row == 0) ? c : c - numCols;
  int S = (local_row == localRows - 1) ? c : c + numCols;

  float temp1, temp2, temp3;
  temp1 = temp2 = tIn[c];
  temp3 = tIn[c + plane];
  tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S] +
            cn * tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * pIn[c] + ct * ambient_temp;

  c += plane;
  W += plane;
  E += plane;
  N += plane;
  S += plane;

  for (int z = 1; z < layers - 1; ++z) {
    temp1 = temp2;
    temp2 = temp3;
    temp3 = tIn[c + plane];
    tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S] +
              cn * tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * pIn[c] + ct * ambient_temp;
    c += plane;
    W += plane;
    E += plane;
    N += plane;
    S += plane;
  }

  temp1 = temp2;
  temp2 = temp3;
  tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S] +
            cn * tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * pIn[c] + ct * ambient_temp;
}

__global__ void hotspot3d_single(
    const float*__restrict__ tIn,
    const float*__restrict__ pIn,
    float*__restrict__ tOut,
    const int numCols,
    const int numRows,
    const int layers,
    const float ce,
    const float cw,
    const float cn,
    const float cs,
    const float ct,
    const float cb,
    const float cc,
    const float stepDivCap)
{
  float amb_temp = 80.0;

  int i = blockDim.x * blockIdx.x + threadIdx.x;
  int j = blockDim.y * blockIdx.y + threadIdx.y;
  int c = i + j * numCols;
  int xy = numCols * numRows;

  int W = (i == 0) ? c : c - 1;
  int E = (i == numCols - 1) ? c : c + 1;
  int N = (j == 0) ? c : c - numCols;
  int S = (j == numRows - 1) ? c : c + numCols;

  float temp1, temp2, temp3;
  temp1 = temp2 = tIn[c];
  temp3 = tIn[c + xy];
  tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
    + cn * tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * pIn[c] + ct * amb_temp;
  c += xy;
  W += xy;
  E += xy;
  N += xy;
  S += xy;

  for (int k = 1; k < layers - 1; ++k) {
    temp1 = temp2;
    temp2 = temp3;
    temp3 = tIn[c + xy];
    tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
      + cn * tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * pIn[c] + ct * amb_temp;
    c += xy;
    W += xy;
    E += xy;
    N += xy;
    S += xy;
  }
  temp1 = temp2;
  temp2 = temp3;
  tOut[c] = cc * temp2 + cw * tIn[W] + ce * tIn[E] + cs * tIn[S]
    + cn * tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * pIn[c] + ct * amb_temp;
}

int main(int argc, char** argv)
{
  if (argc != 7) usage(argc, argv);

  char *pfile = argv[4];
  char *tfile = argv[5];
  char *ofile = argv[6];
  const int iterations = atoi(argv[3]);
  const int numCols = atoi(argv[1]);
  const int numRows = atoi(argv[1]);
  const int layers = atoi(argv[2]);

  float dx = chip_height / numRows;
  float dy = chip_width / numCols;
  float dz = t_chip / layers;

  float Cap = FACTOR_CHIP * SPEC_HEAT_SI * t_chip * dx * dy;
  float Rx = dy / (2.0 * K_SI * t_chip * dx);
  float Ry = dx / (2.0 * K_SI * t_chip * dy);
  float Rz = dz / (K_SI * dx * dy);

  float max_slope = MAX_PD / (FACTOR_CHIP * t_chip * SPEC_HEAT_SI);
  float dt = PRECISION / max_slope;

  float stepDivCap = dt / Cap;
  float ce = stepDivCap / Rx;
  float cw = ce;
  float cn = stepDivCap / Ry;
  float cs = cn;
  float ct = stepDivCap / Rz;
  float cb = ct;
  float cc = 1.0f - (2.0f * ce + 2.0f * cn + 3.0f * ct);
  const float ambient_temp = amb_temp;

  const int size = numCols * numRows * layers;
  float *tIn = (float*) calloc(size, sizeof(float));
  float *pIn = (float*) calloc(size, sizeof(float));
  float *tCopy = (float*) malloc(size * sizeof(float));
  float *tOut = (float*) calloc(size, sizeof(float));

  readinput(tIn, numRows, numCols, layers, tfile);
  readinput(pIn, numRows, numCols, layers, pfile);
  memcpy(tCopy, tIn, size * sizeof(float));

  long long start = get_time();

  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  if (device_count <= 0) throw std::runtime_error("No CUDA devices found.");

  int requested_gpus = get_env_int("HOTSPOT3D_GPUS", device_count);
  int tasks_per_dev = get_env_int("HOTSPOT3D_TASKS_PER_DEV", 1);
  int devs = std::max(1, std::min(device_count, requested_gpus));
  int tasks_total = std::max(devs, devs * tasks_per_dev);

  if (devs == 1 && tasks_total == 1) {
    float *d_tIn = nullptr, *d_pIn = nullptr, *d_tOut = nullptr;
    cudaSetDevice(0);
    cudaMalloc((void**)&d_tIn, sizeof(float) * size);
    cudaMalloc((void**)&d_pIn, sizeof(float) * size);
    cudaMalloc((void**)&d_tOut, sizeof(float) * size);
    cudaMemcpy(d_tIn, tIn, sizeof(float) * size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pIn, pIn, sizeof(float) * size, cudaMemcpyHostToDevice);

    dim3 gridDim(numCols / WG_SIZE_X, numRows / WG_SIZE_Y);
    dim3 blockDim(WG_SIZE_X, WG_SIZE_Y);

    printf("Using devices: 1\n");
    printf("Using tasks: 1 (tasks/dev=1)\n");

    cudaDeviceSynchronize();
    auto kstart = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iterations; ++iter) {
      hotspot3d_single<<<gridDim, blockDim>>>(
          d_tIn, d_pIn, d_tOut, numCols, numRows, layers,
          ce, cw, cn, cs, ct, cb, cc, stepDivCap);
      float *temp = d_tIn;
      d_tIn = d_tOut;
      d_tOut = temp;
    }
    cudaDeviceSynchronize();
    auto kend = std::chrono::steady_clock::now();

    float *d_sel = d_tIn;
    cudaMemcpy(tOut, d_sel, sizeof(float) * size, cudaMemcpyDeviceToHost);
    cudaFree(d_tIn);
    cudaFree(d_pIn);
    cudaFree(d_tOut);

    auto ktime = std::chrono::duration_cast<std::chrono::nanoseconds>(kend - kstart).count();
    printf("Average kernel execution time %f (us)\n", (ktime * 1e-3f) / iterations);

    long long stop = get_time();
    float* answer = (float*)calloc(size, sizeof(float));
    computeTempCPU(pIn, tCopy, answer, numCols, numRows, layers, Cap, Rx, Ry, Rz, dt, amb_temp, iterations);
    float acc = accuracy(tOut, answer, numRows * numCols * layers);
    float time = (float)((stop - start) / (1000.0 * 1000.0));
    printf("Device offloading time: %.3f (s)\n", time);
    printf("Root-mean-square error: %e\n", acc);
    writeoutput(tOut, numRows, numCols, layers, ofile);
    free(answer);
    free(tIn);
    free(pIn);
    free(tCopy);
    free(tOut);
    return 0;
  }

  auto slabs = make_slabs(numRows, tasks_total, devs);

  std::vector<TaskCtx> tasks;
  tasks.reserve(slabs.size());

  for (const auto &slab : slabs) {
    TaskCtx ctx{};
    ctx.slab = slab;

    cudaSetDevice(slab.device);
    cudaStreamCreate(&ctx.stream);

    const size_t elems = slab_elems(slab, numCols, layers);
    cudaMalloc((void**)&ctx.temp_curr, elems * sizeof(float));
    cudaMalloc((void**)&ctx.temp_next, elems * sizeof(float));
    cudaMalloc((void**)&ctx.power, elems * sizeof(float));

    const int src_row = slab.begin_row - slab.halo_top;
    copy_rows_h2d(ctx.temp_curr, tIn, slab.local_rows, numRows, numCols, layers, 0, src_row,
                  slab.local_rows, ctx.stream);
    copy_rows_h2d(ctx.power, pIn, slab.local_rows, numRows, numCols, layers, 0, src_row,
                  slab.local_rows, ctx.stream);
    cudaStreamSynchronize(ctx.stream);
    tasks.push_back(ctx);
  }

  printf("Using devices: %d\n", devs);
  printf("Using tasks: %zu (tasks/dev=%d)\n", tasks.size(), tasks_per_dev);

  std::vector<std::vector<float>> top_rows(tasks.size());
  std::vector<std::vector<float>> bottom_rows(tasks.size());
  for (size_t idx = 0; idx < tasks.size(); ++idx) {
    top_rows[idx].resize(static_cast<size_t>(numCols) * layers);
    bottom_rows[idx].resize(static_cast<size_t>(numCols) * layers);
  }

  auto kstart = std::chrono::steady_clock::now();
  for (int iter = 0; iter < iterations; ++iter) {
    for (auto &task : tasks) {
      cudaSetDevice(task.slab.device);
      const dim3 blockDim(WG_SIZE_X, WG_SIZE_Y);
      const dim3 gridDim((numCols + WG_SIZE_X - 1) / WG_SIZE_X,
                         (task.slab.owned_rows + WG_SIZE_Y - 1) / WG_SIZE_Y);
      hotspot3d_slab<<<gridDim, blockDim, 0, task.stream>>>(
          task.temp_curr, task.power, task.temp_next, numCols, task.slab.local_rows, layers,
          task.slab.halo_top, task.slab.owned_rows,
          ce, cw, cn, cs, ct, cb, cc, stepDivCap, ambient_temp);
    }

    for (auto &task : tasks) {
      cudaSetDevice(task.slab.device);
      cudaStreamSynchronize(task.stream);
      std::swap(task.temp_curr, task.temp_next);
    }

    if (iter + 1 < iterations) {
      for (size_t idx = 0; idx < tasks.size(); ++idx) {
        auto &task = tasks[idx];
        cudaSetDevice(task.slab.device);
        if (task.slab.halo_top) {
          copy_boundary_d2h(top_rows[idx].data(), task.temp_curr, task.slab.local_rows, numCols,
                            layers, task.slab.halo_top, task.stream);
        }
        if (task.slab.halo_bottom) {
          copy_boundary_d2h(bottom_rows[idx].data(), task.temp_curr, task.slab.local_rows, numCols,
                            layers, task.slab.halo_top + task.slab.owned_rows - 1, task.stream);
        }
      }
      for (auto &task : tasks) {
        cudaSetDevice(task.slab.device);
        cudaStreamSynchronize(task.stream);
      }
      for (size_t idx = 0; idx < tasks.size(); ++idx) {
        auto &task = tasks[idx];
        cudaSetDevice(task.slab.device);
        if (task.slab.halo_top) {
          copy_boundary_h2d(task.temp_curr, bottom_rows[idx - 1].data(), task.slab.local_rows, numCols,
                            layers, 0, task.stream);
        }
        if (task.slab.halo_bottom) {
          copy_boundary_h2d(task.temp_curr, top_rows[idx + 1].data(), task.slab.local_rows, numCols,
                            layers, task.slab.halo_top + task.slab.owned_rows, task.stream);
        }
      }
      for (auto &task : tasks) {
        cudaSetDevice(task.slab.device);
        cudaStreamSynchronize(task.stream);
      }
    }
  }
  auto kend = std::chrono::steady_clock::now();

  for (auto &task : tasks) {
    cudaSetDevice(task.slab.device);
    float *final_buf = task.temp_curr;
    copy_rows_d2h(tOut, final_buf, numRows, task.slab.local_rows, numCols, layers,
                  task.slab.begin_row, task.slab.halo_top, task.slab.owned_rows, task.stream);
  }
  for (auto &task : tasks) {
    cudaSetDevice(task.slab.device);
    cudaStreamSynchronize(task.stream);
  }

  for (auto &task : tasks) {
    cudaSetDevice(task.slab.device);
    cudaFree(task.temp_curr);
    cudaFree(task.temp_next);
    cudaFree(task.power);
    cudaStreamDestroy(task.stream);
  }

  auto ktime = std::chrono::duration_cast<std::chrono::nanoseconds>(kend - kstart).count();
  printf("Average kernel execution time %f (us)\n", (ktime * 1e-3f) / iterations);

  long long stop = get_time();

  float* answer = (float*)calloc(size, sizeof(float));
  computeTempCPU(pIn, tCopy, answer, numCols, numRows, layers, Cap, Rx, Ry, Rz, dt, amb_temp, iterations);

  float acc = accuracy(tOut, answer, numRows * numCols * layers);
  float time = (float)((stop - start) / (1000.0 * 1000.0));
  printf("Device offloading time: %.3f (s)\n", time);
  printf("Root-mean-square error: %e\n", acc);

  writeoutput(tOut, numRows, numCols, layers, ofile);

  free(answer);
  free(tIn);
  free(pIn);
  free(tCopy);
  free(tOut);
  return 0;
}
