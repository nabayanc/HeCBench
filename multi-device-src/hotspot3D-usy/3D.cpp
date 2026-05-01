#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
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
};

static int get_env_int(const char *name, int fallback) {
  if (const char *value = std::getenv(name)) {
    char *end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (end != value && *end == '\0' && parsed > 0) return static_cast<int>(parsed);
  }
  return fallback;
}

static bool env_enabled(const char *name) {
  const char *value = std::getenv(name);
  return value && value[0] && std::strcmp(value, "0") != 0;
}

static sycl::queue make_queue() {
  const char *mode = std::getenv("USY_HECBENCH_QUEUE_MODE");
#ifdef HOTSPOT3D_USY_IRIS_TASKGRAPH
  if (mode && std::strcmp(mode, "in_order") == 0) return sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}};
  return sycl::queue{};
#else
  if (mode && std::strcmp(mode, "default") == 0) return sycl::queue{};
  return sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}};
#endif
}

static std::vector<Slab> make_slabs(int num_rows, int tasks_total) {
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
    slabs.push_back({row, owned_rows, halo_top, halo_bottom, owned_rows + halo_top + halo_bottom});
    row += owned_rows;
  }
  return slabs;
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

  int logical_groups = get_env_int("HOTSPOT3D_GPUS", 1);
  int tasks_per_dev = get_env_int("HOTSPOT3D_TASKS_PER_DEV", 1);
  int tasks_total = std::max(logical_groups, logical_groups * tasks_per_dev);
  auto slabs = make_slabs(numRows, tasks_total);
  const bool trace_splits = env_enabled("USY_HECBENCH_TRACE_SPLITS");

  sycl::queue q = make_queue();
  float *d_tIn = sycl::malloc_device<float>(size, q);
  float *d_pIn = sycl::malloc_device<float>(size, q);
  float *d_tOut = sycl::malloc_device<float>(size, q);
  if (!d_tIn || !d_pIn || !d_tOut) throw std::runtime_error("malloc_device failed");

  q.memcpy(d_tIn, tIn, sizeof(float) * size);
  q.memcpy(d_pIn, pIn, sizeof(float) * size);
  q.wait();

  const char *rts = std::getenv("CHARM_SYCL_RTS");
  printf("Using logical device groups: %d\n", logical_groups);
  printf("Using tasks: %zu (tasks/dev=%d)\n", slabs.size(), tasks_per_dev);
  if (rts) printf("Runtime backend: %s\n", rts);
  if (trace_splits) {
    for (size_t idx = 0; idx < slabs.size(); ++idx) {
      const auto &slab = slabs[idx];
      printf("Hotspot3D task %zu: begin_row=%d owned_rows=%d halo_top=%d halo_bottom=%d local_rows=%d\n",
             idx, slab.begin_row, slab.owned_rows, slab.halo_top, slab.halo_bottom, slab.local_rows);
    }
  }

  size_t global_work_size[2];
  size_t local_work_size[2];
  global_work_size[1] = numCols;
  local_work_size[1] = WG_SIZE_X;
  local_work_size[0] = WG_SIZE_Y;

  auto kstart = std::chrono::steady_clock::now();
  for (int iter = 0; iter < iterations; ++iter) {
    for (const auto &slab : slabs) {
      global_work_size[0] = ((size_t)slab.owned_rows + WG_SIZE_Y - 1) / WG_SIZE_Y * WG_SIZE_Y;
      global_work_size[1] = ((size_t)numCols + WG_SIZE_X - 1) / WG_SIZE_X * WG_SIZE_X;
      sycl::range<2> gws(global_work_size[0], global_work_size[1]);
      sycl::range<2> lws(local_work_size[0], local_work_size[1]);
      const int begin_row = slab.begin_row;
      const int owned_rows = slab.owned_rows;
      q.submit([&](sycl::handler &h) {
        h.parallel_for<class hotspot_multi>(
            sycl::nd_range<2>(gws, lws), [=](sycl::nd_item<2> item) {
              int owned_row = item.get_global_id(0);
              float amb_temp = 80.0f;

              int i = item.get_global_id(1);
              if (owned_row >= owned_rows || i >= numCols) return;
              int j = begin_row + owned_row;
              int c = i + j * numCols;
              int xy = numCols * numRows;

              int W = (i == 0)         ? c : c - 1;
              int E = (i == numCols-1) ? c : c + 1;
              int N = (j == 0)         ? c : c - numCols;
              int S = (j == numRows-1) ? c : c + numCols;

              float temp1, temp2, temp3;
              temp1 = temp2 = d_tIn[c];
              temp3 = d_tIn[c+xy];
              d_tOut[c] = cc * temp2 + cw * d_tIn[W] + ce * d_tIn[E] + cs * d_tIn[S]
                + cn * d_tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * d_pIn[c] + ct * amb_temp;
              c += xy;
              W += xy;
              E += xy;
              N += xy;
              S += xy;

              for (int k = 1; k < layers-1; ++k) {
                  temp1 = temp2;
                  temp2 = temp3;
                  temp3 = d_tIn[c+xy];
                  d_tOut[c] = cc * temp2 + cw * d_tIn[W] + ce * d_tIn[E] + cs * d_tIn[S]
                    + cn * d_tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * d_pIn[c] + ct * amb_temp;
                  c += xy;
                  W += xy;
                  E += xy;
                  N += xy;
                  S += xy;
              }
              temp1 = temp2;
              temp2 = temp3;
              d_tOut[c] = cc * temp2 + cw * d_tIn[W] + ce * d_tIn[E] + cs * d_tIn[S]
                + cn * d_tIn[N] + cb * temp1 + ct * temp3 + stepDivCap * d_pIn[c] + ct * amb_temp;
            });
      });
    }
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
