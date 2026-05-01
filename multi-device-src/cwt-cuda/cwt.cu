#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using real_t = double;

static void cuda_check(cudaError_t code, const char *expr, const char *file, int line) {
  if (code != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at ") + file + ":" + std::to_string(line) +
                             " for " + expr + ": " + cudaGetErrorString(code));
  }
}

#define CUDA_CHECK(expr) cuda_check((expr), #expr, __FILE__, __LINE__)

static std::string getenv_or(const char *name, const char *def) {
  const char *v = std::getenv(name);
  if (!v || std::string(v).empty()) return std::string(def);
  return std::string(v);
}

static inline real_t mexican_hat_host(real_t x) {
  const real_t x2 = x * x;
  return (real_t(1) - x2) * std::exp(real_t(-0.5) * x2);
}

__device__ inline real_t mexican_hat_device(real_t x) {
  const real_t x2 = x * x;
  return (real_t(1) - x2) * exp(real_t(-0.5) * x2);
}

struct Task {
  std::int64_t a0;
  std::int64_t a1;
  int qi;
};

struct RunResult {
  std::string mode;
  std::int64_t N, A, B;
  int devices;
  int queues;
  int tasks_per_dev;
  int tasks_total;
  double fwd_wall_s, inv_wall_s, total_wall_s;
  double fwd_gflops, inv_gflops, total_gflops;
  double rel_err;
  int cwt_all_finite;
  int out_all_finite;
};

static std::vector<real_t> linspace(real_t lo, real_t hi, std::int64_t n) {
  std::vector<real_t> v(n);
  if (n <= 1) {
    if (n == 1) v[0] = lo;
    return v;
  }
  for (std::int64_t i = 0; i < n; ++i) {
    real_t t = real_t(i) / real_t(n - 1);
    v[i] = lo + (hi - lo) * t;
  }
  return v;
}

static std::vector<real_t> build_test_signal(std::int64_t N) {
  const real_t pi = real_t(M_PI);
  std::vector<real_t> x(N), fx(N);
  for (std::int64_t i = 0; i < N; ++i) x[i] = real_t(i) / real_t(N - 1);
  for (std::int64_t i = 0; i < N; ++i) {
    const real_t xi = x[i];
    fx[i] =
        std::sin(real_t(40) * pi * xi) * std::exp(real_t(-100) * pi * (xi - real_t(2)) * (xi - real_t(2))) +
        (std::sin(real_t(40) * pi * xi) + real_t(2) * std::cos(real_t(160) * pi * xi)) *
            std::exp(real_t(-50) * pi * (xi - real_t(0.5)) * (xi - real_t(0.5))) +
        real_t(2) * std::sin(real_t(160) * pi * xi) * std::exp(real_t(-100) * pi * (xi - real_t(0.8)) * (xi - real_t(0.8)));
  }
  return fx;
}

static std::vector<Task> make_tasks_assign_devices(std::int64_t A, int tasks_total, int D) {
  tasks_total = std::max(1, std::min<int>(tasks_total, (int)A));
  std::int64_t base = A / tasks_total;
  std::int64_t rem = A % tasks_total;

  std::vector<Task> tasks;
  tasks.reserve(tasks_total);

  std::int64_t a = 0;
  for (int i = 0; i < tasks_total; ++i) {
    std::int64_t cnt = base + (i < rem ? 1 : 0);
    Task t{a, a + cnt, (D > 0) ? (i % D) : 0};
    a = t.a1;
    tasks.push_back(t);
  }
  return tasks;
}

static std::vector<std::vector<Task>> group_tasks_by_device(const std::vector<Task> &tasks, int D) {
  std::vector<std::vector<Task>> grouped(D);
  for (const auto &t : tasks) grouped[t.qi].push_back(t);
  return grouped;
}

static double gflops_phase(std::int64_t B, std::int64_t A, std::int64_t N, double seconds) {
  long double flops = (long double)2.0 * (long double)B * (long double)A * (long double)N * (long double)N;
  return (seconds > 0) ? (double)(flops / seconds / 1e9L) : 0.0;
}

static double gflops_total(std::int64_t B, std::int64_t A, std::int64_t N, double seconds) {
  long double flops = (long double)4.0 * (long double)B * (long double)A * (long double)N * (long double)N;
  return (seconds > 0) ? (double)(flops / seconds / 1e9L) : 0.0;
}

static bool all_finite(const std::vector<real_t> &v) {
  for (real_t x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

static double rel_err_l2(const std::vector<real_t> &fx, const std::vector<real_t> &out) {
  long double num = 0.0L, den = 0.0L;
  for (size_t i = 0; i < fx.size(); ++i) {
    long double d = (long double)fx[i] - (long double)out[i];
    num += d * d;
    den += (long double)fx[i] * (long double)fx[i];
  }
  if (den == 0.0L) return std::numeric_limits<double>::infinity();
  return (double)(std::sqrt((double)num) / std::sqrt((double)den));
}

__global__ void forward_kernel(const real_t *fx_dev, const real_t *scales_dev, const real_t *trans_dev, real_t *out_dev,
                               std::int64_t B, std::int64_t N, std::int64_t a0, std::int64_t a_count, real_t dt) {
  std::int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  std::int64_t total = B * a_count * N;
  if (idx >= total) return;

  std::int64_t n = idx % N;
  std::int64_t tmp = idx / N;
  std::int64_t a_local = tmp % a_count;
  std::int64_t bb = tmp / a_count;

  std::int64_t a_idx = a0 + a_local;
  real_t aval = scales_dev[a_idx];
  real_t inv_sqrt_a = real_t(1) / sqrt(aval);
  real_t tn = trans_dev[n];

  real_t sum = 0;
  for (std::int64_t k = 0; k < N; ++k) {
    real_t tk = trans_dev[k];
    real_t x = (tk - tn) / aval;
    real_t w = inv_sqrt_a * mexican_hat_device(x);
    sum += fx_dev[bb * N + k] * w;
  }

  out_dev[(bb * a_count + a_local) * N + n] = sum * dt;
}

__global__ void inverse_terms_kernel(const real_t *scales_dev, const real_t *trans_dev, const real_t *cwt_dev_full,
                                     real_t *out_terms_dev, std::int64_t B, std::int64_t A, std::int64_t N,
                                     std::int64_t a0, std::int64_t a_count, real_t db, real_t da, real_t Cpsi) {
  std::int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  std::int64_t total = B * a_count * N;
  if (idx >= total) return;

  std::int64_t n = idx % N;
  std::int64_t tmp = idx / N;
  std::int64_t a_local = tmp % a_count;
  std::int64_t bb = tmp / a_count;

  real_t bn = trans_dev[n];
  std::int64_t a_idx = a0 + a_local;
  real_t aval = scales_dev[a_idx];
  real_t inv_sqrt_a = real_t(1) / sqrt(aval);
  real_t coeff = (db * da) / (Cpsi * aval * aval);

  real_t sum = 0;
  for (std::int64_t k = 0; k < N; ++k) {
    real_t bk = trans_dev[k];
    real_t x = (bk - bn) / aval;
    real_t w = inv_sqrt_a * mexican_hat_device(x);
    real_t c = cwt_dev_full[(bb * A + a_idx) * N + k];
    sum += c * w;
  }

  out_terms_dev[(bb * a_count + a_local) * N + n] = sum * coeff;
}

__global__ void inverse_reduce_kernel(const real_t *out_terms_dev, real_t *out_dev, std::int64_t B, std::int64_t N,
                                      std::int64_t a_count) {
  std::int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  std::int64_t total = B * N;
  if (idx >= total) return;

  std::int64_t n = idx % N;
  std::int64_t bb = idx / N;

  real_t acc_task = 0;
  for (std::int64_t a_local = 0; a_local < a_count; ++a_local) {
    acc_task += out_terms_dev[(bb * a_count + a_local) * N + n];
  }

  out_dev[bb * N + n] += acc_task;
}

static RunResult run_once(std::int64_t N, std::int64_t B, int use_gpus, int tasks_per_dev, bool conventional_mode) {
  if (!conventional_mode) {
    throw std::runtime_error("cwt-cuda supports only --mode conventional");
  }

  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count <= 0) throw std::runtime_error("No CUDA devices found.");

  std::int64_t A = N;
  std::vector<real_t> fx1 = build_test_signal(N);
  std::vector<real_t> fx(B * N);
  for (std::int64_t b = 0; b < B; ++b) std::copy(fx1.begin(), fx1.end(), fx.begin() + b * N);

  std::vector<real_t> scales = linspace(real_t(0.01), real_t(0.10), A);
  std::vector<real_t> trans = linspace(real_t(-1.0), real_t(1.0), N);

  const real_t dt = trans[1] - trans[0];
  const real_t db = trans[1] - trans[0];
  const real_t da = (A > 1) ? (scales[1] - scales[0]) : real_t(0);
  const real_t Cpsi = real_t(2) * real_t(M_PI) / real_t(3);

  int D = (use_gpus <= 0) ? device_count : std::min(use_gpus, device_count);
  if (D <= 0) throw std::runtime_error("No devices selected.");
  int Q = D;
  int tasks_total_req = std::max(D, tasks_per_dev * D);
  std::vector<Task> tasks = make_tasks_assign_devices(A, tasks_total_req, D);
  auto tasks_by_dev = group_tasks_by_device(tasks, D);

  std::vector<real_t> cwt(B * A * N);
  std::vector<real_t> out(B * N, real_t(0));

  struct DevBuf {
    real_t *fx = nullptr;
    real_t *scales = nullptr;
    real_t *trans = nullptr;
    real_t *cwt = nullptr;
  };
  std::vector<DevBuf> bufs(D);
  std::vector<cudaStream_t> streams(D);

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));
    CUDA_CHECK(cudaStreamCreate(&streams[d]));

    CUDA_CHECK(cudaMalloc(&bufs[d].fx, sizeof(real_t) * B * N));
    CUDA_CHECK(cudaMalloc(&bufs[d].scales, sizeof(real_t) * A));
    CUDA_CHECK(cudaMalloc(&bufs[d].trans, sizeof(real_t) * N));

    CUDA_CHECK(cudaMemcpyAsync(bufs[d].fx, fx.data(), sizeof(real_t) * B * N, cudaMemcpyHostToDevice, streams[d]));
    CUDA_CHECK(cudaMemcpyAsync(bufs[d].scales, scales.data(), sizeof(real_t) * A, cudaMemcpyHostToDevice, streams[d]));
    CUDA_CHECK(cudaMemcpyAsync(bufs[d].trans, trans.data(), sizeof(real_t) * N, cudaMemcpyHostToDevice, streams[d]));
  }

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));
    CUDA_CHECK(cudaStreamSynchronize(streams[d]));
  }

  auto t0 = std::chrono::high_resolution_clock::now();

  struct Pending {
    int dev;
    std::int64_t a0;
    std::int64_t a1;
    real_t *out_dev;
  };
  std::vector<Pending> pend;
  pend.reserve(tasks.size());

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));
    for (const auto &task : tasks_by_dev[d]) {
      std::int64_t a0 = task.a0;
      std::int64_t a1 = task.a1;
      std::int64_t a_count = a1 - a0;

      real_t *out_dev = nullptr;
      CUDA_CHECK(cudaMalloc(&out_dev, sizeof(real_t) * B * a_count * N));

      std::int64_t total = B * a_count * N;
      int threads = 256;
      int blocks = (int)((total + threads - 1) / threads);
      forward_kernel<<<blocks, threads, 0, streams[d]>>>(
          bufs[d].fx, bufs[d].scales, bufs[d].trans, out_dev, B, N, a0, a_count, dt);
      CUDA_CHECK(cudaGetLastError());

      pend.push_back({d, a0, a1, out_dev});
    }
  }

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));
    CUDA_CHECK(cudaStreamSynchronize(streams[d]));
  }

  for (const auto &p : pend) {
    CUDA_CHECK(cudaSetDevice(p.dev));
    std::int64_t a0 = p.a0;
    std::int64_t a1 = p.a1;
    std::int64_t a_count = a1 - a0;
    std::vector<real_t> tmp(B * a_count * N);
    CUDA_CHECK(cudaMemcpy(tmp.data(), p.out_dev, sizeof(real_t) * B * a_count * N, cudaMemcpyDeviceToHost));

    for (std::int64_t bb = 0; bb < B; ++bb) {
      real_t *dst = cwt.data() + (bb * A + a0) * N;
      const real_t *src = tmp.data() + (bb * a_count) * N;
      std::copy(src, src + a_count * N, dst);
    }
    CUDA_CHECK(cudaFree(p.out_dev));
  }

  auto t1 = std::chrono::high_resolution_clock::now();
  double fwd_wall_s = std::chrono::duration<double>(t1 - t0).count();

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));
    CUDA_CHECK(cudaMalloc(&bufs[d].cwt, sizeof(real_t) * B * A * N));
    CUDA_CHECK(cudaMemcpyAsync(bufs[d].cwt, cwt.data(), sizeof(real_t) * B * A * N, cudaMemcpyHostToDevice, streams[d]));
  }

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));
    CUDA_CHECK(cudaStreamSynchronize(streams[d]));
  }

  auto t2 = std::chrono::high_resolution_clock::now();

  std::vector<std::vector<real_t>> out_partials(D, std::vector<real_t>(B * N, real_t(0)));

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));

    real_t *out_part_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&out_part_dev, sizeof(real_t) * B * N));
    CUDA_CHECK(cudaMemset(out_part_dev, 0, sizeof(real_t) * B * N));

    for (const auto &task : tasks_by_dev[d]) {
      std::int64_t a0 = task.a0;
      std::int64_t a1 = task.a1;
      std::int64_t a_count = a1 - a0;

      real_t *out_terms_dev = nullptr;
      CUDA_CHECK(cudaMalloc(&out_terms_dev, sizeof(real_t) * B * a_count * N));

      std::int64_t total = B * a_count * N;
      int threads = 256;
      int blocks = (int)((total + threads - 1) / threads);
      inverse_terms_kernel<<<blocks, threads, 0, streams[d]>>>(
          bufs[d].scales, bufs[d].trans, bufs[d].cwt, out_terms_dev, B, A, N, a0, a_count, db, da, Cpsi);
      CUDA_CHECK(cudaGetLastError());

      total = B * N;
      blocks = (int)((total + threads - 1) / threads);
      inverse_reduce_kernel<<<blocks, threads, 0, streams[d]>>>(out_terms_dev, out_part_dev, B, N, a_count);
      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaStreamSynchronize(streams[d]));
      CUDA_CHECK(cudaFree(out_terms_dev));
    }

    CUDA_CHECK(cudaMemcpy(out_partials[d].data(), out_part_dev, sizeof(real_t) * B * N, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(out_part_dev));
  }

  std::fill(out.begin(), out.end(), real_t(0));
  for (int d = 0; d < D; ++d) {
    for (std::int64_t i = 0; i < B * N; ++i) out[i] += out_partials[d][i];
  }

  auto t3 = std::chrono::high_resolution_clock::now();
  double inv_wall_s = std::chrono::duration<double>(t3 - t2).count();

  for (int d = 0; d < D; ++d) {
    CUDA_CHECK(cudaSetDevice(d));
    CUDA_CHECK(cudaFree(bufs[d].cwt));
    CUDA_CHECK(cudaFree(bufs[d].fx));
    CUDA_CHECK(cudaFree(bufs[d].scales));
    CUDA_CHECK(cudaFree(bufs[d].trans));
    CUDA_CHECK(cudaStreamDestroy(streams[d]));
  }

  double rel_err = rel_err_l2(fx, out);

  RunResult r;
  r.mode = "conventional";
  r.N = N;
  r.A = A;
  r.B = B;
  r.devices = D;
  r.queues = Q;
  r.tasks_per_dev = tasks_per_dev;
  r.tasks_total = (int)tasks.size();
  r.fwd_wall_s = fwd_wall_s;
  r.inv_wall_s = inv_wall_s;
  r.total_wall_s = fwd_wall_s + inv_wall_s;
  r.fwd_gflops = gflops_phase(B, A, N, fwd_wall_s);
  r.inv_gflops = gflops_phase(B, A, N, inv_wall_s);
  r.total_gflops = gflops_total(B, A, N, r.total_wall_s);
  r.rel_err = rel_err;
  r.cwt_all_finite = all_finite(cwt) ? 1 : 0;
  r.out_all_finite = all_finite(out) ? 1 : 0;
  return r;
}

int main(int argc, char **argv) {
  std::string mode = "conventional";
  std::int64_t N = 4096;
  std::int64_t B = 1;
  int gpus = 1;
  std::string sweep = "1";
  std::string csv_path = "cwt_results.csv";

  auto need = [&](int &i, const char *name) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
    return std::string(argv[++i]);
  };

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode") mode = need(i, "--mode");
    else if (a == "--N") N = std::stoll(need(i, "--N"));
    else if (a == "--B") B = std::stoll(need(i, "--B"));
    else if (a == "--gpus") gpus = std::stoi(need(i, "--gpus"));
    else if (a == "--sweep") sweep = need(i, "--sweep");
    else if (a == "--csv") csv_path = need(i, "--csv");
    else throw std::runtime_error("Unknown arg: " + a);
  }

  bool conventional = true;
  if (mode == "conventional") conventional = true;
  else if (mode == "unisycl") conventional = false;
  else throw std::runtime_error("mode must be conventional or unisycl");

  std::vector<int> tpd_list;
  {
    size_t pos = 0;
    while (pos < sweep.size()) {
      size_t comma = sweep.find(',', pos);
      std::string tok = (comma == std::string::npos) ? sweep.substr(pos) : sweep.substr(pos, comma - pos);
      tok.erase(std::remove_if(tok.begin(), tok.end(), [](unsigned char c) { return std::isspace(c); }), tok.end());
      if (!tok.empty()) tpd_list.push_back(std::stoi(tok));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    if (tpd_list.empty()) tpd_list.push_back(1);
  }

  std::vector<RunResult> results;
  results.reserve(tpd_list.size());

  for (int tpd : tpd_list) {
    auto r = run_once(N, B, gpus, tpd, conventional);
    results.push_back(r);

    std::cout << "\nmode=" << r.mode
              << " D=" << r.devices
              << " Q=" << r.queues
              << " tasks_total=" << r.tasks_total
              << " (tasks/dev=" << r.tasks_per_dev << ")\n";
    std::cout << "  forward_wall_s=" << r.fwd_wall_s << "  GFLOP/s≈" << r.fwd_gflops << "\n";
    std::cout << "  inverse_wall_s=" << r.inv_wall_s << "  GFLOP/s≈" << r.inv_gflops << "\n";
    std::cout << "  total_wall_s=" << r.total_wall_s << "    GFLOP/s≈" << r.total_gflops << "\n";
    std::cout << "  rel_err=" << r.rel_err
              << "  finite(cwt)=" << r.cwt_all_finite
              << "  finite(out)=" << r.out_all_finite << "\n";
  }

  std::string impl = getenv_or("CWT_IMPL", "CUDA");
  std::string machine = getenv_or("CWT_MACHINE", "UnknownMachine");
  std::string backend = getenv_or("CWT_BACKEND", "UnknownBackend");

  const std::string header =
      "implementation,machine,backend,"
      "N,B,A,devices,tasks_per_dev,tasks_total,"
      "fwd_wall_s,inv_wall_s,total_wall_s,"
      "fwd_gflops,inv_gflops,total_gflops,rel_err\n";

  bool need_header = true;
  {
    std::ifstream in(csv_path, std::ios::binary);
    if (in.good()) {
      in.seekg(0, std::ios::end);
      if (in.tellg() > 0) need_header = false;
    }
  }

  std::ofstream f(csv_path, std::ios::app);
  if (!f) throw std::runtime_error("Failed to open CSV: " + csv_path);
  if (need_header) f << header;

  for (const auto &r : results) {
    f << impl << ","
      << machine << ","
      << backend << ","
      << r.N << ","
      << r.B << ","
      << r.A << ","
      << r.devices << ","
      << r.tasks_per_dev << ","
      << r.tasks_total << ","
      << r.fwd_wall_s << ","
      << r.inv_wall_s << ","
      << r.total_wall_s << ","
      << r.fwd_gflops << ","
      << r.inv_gflops << ","
      << r.total_gflops << ","
      << r.rel_err << "\n";
  }

  std::cout << "\nAppended CSV: " << csv_path << "\n";
  return 0;
}
