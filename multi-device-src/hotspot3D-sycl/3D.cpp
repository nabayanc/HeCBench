#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

#include "3D_helper.h"

#define TOL      (0.001)
#define STR_SIZE (256)
#define MAX_PD   (3.0e6)

/* required precision in degrees */
#define PRECISION    0.001
#define SPEC_HEAT_SI 1.75e6
#define K_SI         100

/* capacitance fitting factor */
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
  sycl::queue queue;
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

static void copy_rows_h2d(sycl::queue &q, float *dst, const float *src, int local_rows, int num_rows,
                          int num_cols, int layers, int dst_row, int src_row, int rows) {
  const size_t row_bytes = static_cast<size_t>(rows) * num_cols * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    q.memcpy(dst + z * local_rows * num_cols + dst_row * num_cols,
             src + z * num_rows * num_cols + src_row * num_cols, row_bytes);
  }
}

static void copy_rows_d2h(sycl::queue &q, float *dst, const float *src, int num_rows, int local_rows,
                          int num_cols, int layers, int dst_row, int src_row, int rows) {
  const size_t row_bytes = static_cast<size_t>(rows) * num_cols * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    q.memcpy(dst + z * num_rows * num_cols + dst_row * num_cols,
             src + z * local_rows * num_cols + src_row * num_cols, row_bytes);
  }
}

static void copy_boundary_d2h(sycl::queue &q, float *dst, const float *src, int local_rows,
                              int num_cols, int layers, int src_row) {
  const size_t row_bytes = static_cast<size_t>(num_cols) * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    q.memcpy(dst + z * num_cols,
             src + z * local_rows * num_cols + src_row * num_cols, row_bytes);
  }
}

static void copy_boundary_h2d(sycl::queue &q, float *dst, const float *src, int local_rows,
                              int num_cols, int layers, int dst_row) {
  const size_t row_bytes = static_cast<size_t>(num_cols) * sizeof(float);
  for (int z = 0; z < layers; ++z) {
    q.memcpy(dst + z * local_rows * num_cols + dst_row * num_cols,
             src + z * num_cols, row_bytes);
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

  std::vector<sycl::device> gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (gpus.empty()) throw std::runtime_error("No SYCL GPU devices found.");

  int requested_gpus = get_env_int("HOTSPOT3D_GPUS", (int)gpus.size());
  int tasks_per_dev = get_env_int("HOTSPOT3D_TASKS_PER_DEV", 1);
  int devs = std::max(1, std::min((int)gpus.size(), requested_gpus));
  int tasks_total = std::max(devs, devs * tasks_per_dev);

  if (devs == 1 && tasks_total == 1) {
    sycl::queue q(gpus[0], sycl::property_list{sycl::property::queue::in_order{}});
    float *d_tIn = sycl::malloc_device<float>(size, q);
    float *d_pIn = sycl::malloc_device<float>(size, q);
    float *d_tOut = sycl::malloc_device<float>(size, q);
    if (!d_tIn || !d_pIn || !d_tOut) throw std::runtime_error("malloc_device failed");
    q.memcpy(d_tIn, tIn, sizeof(float) * size);
    q.memcpy(d_pIn, pIn, sizeof(float) * size);
    q.wait();

    printf("Using devices: 1\n");
    printf("Using tasks: 1 (tasks/dev=1)\n");

    auto kstart = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iterations; ++iter) {
      q.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(numRows, numCols), sycl::range<2>(WG_SIZE_Y, WG_SIZE_X)),
            [=](sycl::nd_item<2> item) {
              const int row = static_cast<int>(item.get_global_id(0));
              const int col = static_cast<int>(item.get_global_id(1));
              int c = col + row * numCols;
              const int plane = numRows * numCols;
              int W = (col == 0) ? c : c - 1;
              int E = (col == numCols - 1) ? c : c + 1;
              int N = (row == 0) ? c : c - numCols;
              int S = (row == numRows - 1) ? c : c + numCols;

              float temp1, temp2, temp3;
              temp1 = temp2 = d_tIn[c];
              temp3 = d_tIn[c + plane];
              d_tOut[c] = cc * temp2 + cw * d_tIn[W] + ce * d_tIn[E] + cs * d_tIn[S] +
                          cn * d_tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * d_pIn[c] + ct * ambient_temp;
              c += plane;
              W += plane;
              E += plane;
              N += plane;
              S += plane;

              for (int z = 1; z < layers - 1; ++z) {
                temp1 = temp2;
                temp2 = temp3;
                temp3 = d_tIn[c + plane];
                d_tOut[c] = cc * temp2 + cw * d_tIn[W] + ce * d_tIn[E] + cs * d_tIn[S] +
                            cn * d_tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * d_pIn[c] + ct * ambient_temp;
                c += plane;
                W += plane;
                E += plane;
                N += plane;
                S += plane;
              }

              temp1 = temp2;
              temp2 = temp3;
              d_tOut[c] = cc * temp2 + cw * d_tIn[W] + ce * d_tIn[E] + cs * d_tIn[S] +
                          cn * d_tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * d_pIn[c] + ct * ambient_temp;
            });
      });
      q.wait();
      std::swap(d_tIn, d_tOut);
    }
    auto kend = std::chrono::steady_clock::now();

    float *d_sel = d_tIn;
    q.memcpy(tOut, d_sel, sizeof(float) * size).wait();
    sycl::free(d_tIn, q);
    sycl::free(d_pIn, q);
    sycl::free(d_tOut, q);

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
    TaskCtx ctx{slab, sycl::queue(gpus[slab.device], sycl::property_list{sycl::property::queue::in_order{}}),
                nullptr, nullptr, nullptr};
    const size_t elems = slab_elems(slab, numCols, layers);
    ctx.temp_curr = sycl::malloc_device<float>(elems, ctx.queue);
    ctx.temp_next = sycl::malloc_device<float>(elems, ctx.queue);
    ctx.power = sycl::malloc_device<float>(elems, ctx.queue);
    if (!ctx.temp_curr || !ctx.temp_next || !ctx.power) throw std::runtime_error("malloc_device failed");

    const int src_row = slab.begin_row - slab.halo_top;
    copy_rows_h2d(ctx.queue, ctx.temp_curr, tIn, slab.local_rows, numRows, numCols, layers, 0, src_row,
                  slab.local_rows);
    copy_rows_h2d(ctx.queue, ctx.power, pIn, slab.local_rows, numRows, numCols, layers, 0, src_row,
                  slab.local_rows);
    ctx.queue.wait();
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
      float *temp_curr = task.temp_curr;
      float *temp_next = task.temp_next;
      float *power = task.power;
      const int local_rows = task.slab.local_rows;
      const int halo_top = task.slab.halo_top;
      const int owned_rows = task.slab.owned_rows;
      const float ambient = ambient_temp;
      const size_t gws_y = ((size_t)owned_rows + WG_SIZE_Y - 1) / WG_SIZE_Y * WG_SIZE_Y;
      const size_t gws_x = ((size_t)numCols + WG_SIZE_X - 1) / WG_SIZE_X * WG_SIZE_X;
      task.queue.submit([&](sycl::handler &h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gws_y, gws_x), sycl::range<2>(WG_SIZE_Y, WG_SIZE_X)),
            [=](sycl::nd_item<2> item) {
              const int owned_row = static_cast<int>(item.get_global_id(0));
              const int col = static_cast<int>(item.get_global_id(1));
              if (col >= numCols || owned_row >= owned_rows) return;

              const int row = halo_top + owned_row;
              int c = col + row * numCols;
              const int plane = local_rows * numCols;
              int W = (col == 0) ? c : c - 1;
              int E = (col == numCols - 1) ? c : c + 1;
              int N = (row == 0) ? c : c - numCols;
              int S = (row == local_rows - 1) ? c : c + numCols;

              float temp1, temp2, temp3;
              temp1 = temp2 = temp_curr[c];
              temp3 = temp_curr[c + plane];
              temp_next[c] = cc * temp2 + cw * temp_curr[W] + ce * temp_curr[E] + cs * temp_curr[S] +
                             cn * temp_curr[N] + cb * temp1 + ct * temp3 + stepDivCap * power[c] + ct * ambient;
              c += plane;
              W += plane;
              E += plane;
              N += plane;
              S += plane;

              for (int z = 1; z < layers - 1; ++z) {
                temp1 = temp2;
                temp2 = temp3;
                temp3 = temp_curr[c + plane];
                temp_next[c] = cc * temp2 + cw * temp_curr[W] + ce * temp_curr[E] + cs * temp_curr[S] +
                               cn * temp_curr[N] + cb * temp1 + ct * temp3 + stepDivCap * power[c] + ct * ambient;
                c += plane;
                W += plane;
                E += plane;
                N += plane;
                S += plane;
              }

              temp1 = temp2;
              temp2 = temp3;
              temp_next[c] = cc * temp2 + cw * temp_curr[W] + ce * temp_curr[E] + cs * temp_curr[S] +
                             cn * temp_curr[N] + cb * temp1 + ct * temp3 + stepDivCap * power[c] + ct * ambient;
            });
      });
    }

    for (auto &task : tasks) {
      task.queue.wait();
      std::swap(task.temp_curr, task.temp_next);
    }

    if (iter + 1 < iterations) {
      for (size_t idx = 0; idx < tasks.size(); ++idx) {
        auto &task = tasks[idx];
        if (task.slab.halo_top) {
          copy_boundary_d2h(task.queue, top_rows[idx].data(), task.temp_curr, task.slab.local_rows,
                            numCols, layers, task.slab.halo_top);
        }
        if (task.slab.halo_bottom) {
          copy_boundary_d2h(task.queue, bottom_rows[idx].data(), task.temp_curr, task.slab.local_rows,
                            numCols, layers, task.slab.halo_top + task.slab.owned_rows - 1);
        }
      }
      for (auto &task : tasks) task.queue.wait();
      for (size_t idx = 0; idx < tasks.size(); ++idx) {
        auto &task = tasks[idx];
        if (task.slab.halo_top) {
          copy_boundary_h2d(task.queue, task.temp_curr, bottom_rows[idx - 1].data(), task.slab.local_rows,
                            numCols, layers, 0);
        }
        if (task.slab.halo_bottom) {
          copy_boundary_h2d(task.queue, task.temp_curr, top_rows[idx + 1].data(), task.slab.local_rows,
                            numCols, layers, task.slab.halo_top + task.slab.owned_rows);
        }
      }
      for (auto &task : tasks) task.queue.wait();
    }
  }
  auto kend = std::chrono::steady_clock::now();

  for (auto &task : tasks) {
    float *final_buf = task.temp_curr;
    copy_rows_d2h(task.queue, tOut, final_buf, numRows, task.slab.local_rows, numCols, layers,
                  task.slab.begin_row, task.slab.halo_top, task.slab.owned_rows);
  }
  for (auto &task : tasks) task.queue.wait();

  for (auto &task : tasks) {
    sycl::free(task.temp_curr, task.queue);
    sycl::free(task.temp_next, task.queue);
    sycl::free(task.power, task.queue);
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
