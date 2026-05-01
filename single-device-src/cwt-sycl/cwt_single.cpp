// cwt_single.cpp
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using real_t = double;

static std::string getenv_or(const char *name, const char *def) {
  const char *v = std::getenv(name);
  if (!v || std::string(v).empty()) return std::string(def);
  return std::string(v);
}

static inline real_t mexican_hat(real_t x) {
  const real_t x2 = x * x;
  return (real_t(1) - x2) * sycl::exp(real_t(-0.5) * x2);
}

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
        std::sin(real_t(40) * pi * xi) *
            std::exp(real_t(-100) * pi * (xi - real_t(2)) * (xi - real_t(2))) +
        (std::sin(real_t(40) * pi * xi) + real_t(2) * std::cos(real_t(160) * pi * xi)) *
            std::exp(real_t(-50) * pi * (xi - real_t(0.5)) * (xi - real_t(0.5))) +
        real_t(2) * std::sin(real_t(160) * pi * xi) *
            std::exp(real_t(-100) * pi * (xi - real_t(0.8)) * (xi - real_t(0.8)));
  }
  return fx;
}

static double gflops_phase(std::int64_t B, std::int64_t A, std::int64_t N, double seconds) {
  long double flops = (long double)2.0 * (long double)B * (long double)A *
                      (long double)N * (long double)N;
  return (seconds > 0) ? (double)(flops / seconds / 1e9L) : 0.0;
}

static double gflops_total(std::int64_t B, std::int64_t A, std::int64_t N, double seconds) {
  long double flops = (long double)4.0 * (long double)B * (long double)A *
                      (long double)N * (long double)N;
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

static RunResult run_once(std::int64_t N, std::int64_t B) {
  std::vector<sycl::device> gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (gpus.empty()) throw std::runtime_error("No SYCL GPU devices found.");

  sycl::queue q(gpus[0]);
  std::int64_t A = N;

  std::vector<real_t> fx1 = build_test_signal(N);
  std::vector<real_t> fx(B * N);
  for (std::int64_t b = 0; b < B; ++b) std::copy(fx1.begin(), fx1.end(), fx.begin() + b * N);

  std::vector<real_t> scales = linspace(real_t(0.01), real_t(0.10), A);
  std::vector<real_t> trans = linspace(real_t(-1.0), real_t(1.0), N);
  std::vector<real_t> cwt(B * A * N);
  std::vector<real_t> out(B * N, real_t(0));

  const real_t dt = trans[1] - trans[0];
  const real_t db = trans[1] - trans[0];
  const real_t da = (A > 1) ? (scales[1] - scales[0]) : real_t(0);
  const real_t Cpsi = real_t(2) * real_t(M_PI) / real_t(3);

  real_t *fx_dev = sycl::malloc_device<real_t>(B * N, q);
  real_t *scales_dev = sycl::malloc_device<real_t>(A, q);
  real_t *trans_dev = sycl::malloc_device<real_t>(N, q);
  real_t *cwt_dev = sycl::malloc_device<real_t>(B * A * N, q);
  real_t *out_dev = sycl::malloc_device<real_t>(B * N, q);
  real_t *terms_dev = sycl::malloc_device<real_t>(B * A * N, q);
  if (!fx_dev || !scales_dev || !trans_dev || !cwt_dev || !out_dev || !terms_dev) {
    throw std::runtime_error("malloc_device failed");
  }

  q.memcpy(fx_dev, fx.data(), sizeof(real_t) * B * N);
  q.memcpy(scales_dev, scales.data(), sizeof(real_t) * A);
  q.memcpy(trans_dev, trans.data(), sizeof(real_t) * N);
  q.wait();

  auto t0 = std::chrono::high_resolution_clock::now();
  q.submit([=](sycl::handler &h) {
    h.parallel_for(sycl::range<3>{(size_t)B, (size_t)A, (size_t)N}, [=](sycl::id<3> idx) {
      const std::int64_t bb = (std::int64_t)idx[0];
      const std::int64_t a = (std::int64_t)idx[1];
      const std::int64_t n = (std::int64_t)idx[2];
      const real_t aval = scales_dev[a];
      const real_t inv_sqrt_a = real_t(1) / sycl::sqrt(aval);
      const real_t tn = trans_dev[n];
      real_t sum = 0;
      for (std::int64_t k = 0; k < N; ++k) {
        const real_t tk = trans_dev[k];
        const real_t x = (tk - tn) / aval;
        const real_t w = inv_sqrt_a * mexican_hat(x);
        sum += fx_dev[bb * N + k] * w;
      }
      cwt_dev[(bb * A + a) * N + n] = sum * dt;
    });
  });
  q.wait();
  auto t1 = std::chrono::high_resolution_clock::now();

  q.memset(out_dev, 0, sizeof(real_t) * B * N);
  auto t2 = std::chrono::high_resolution_clock::now();
  q.submit([=](sycl::handler &h) {
    h.parallel_for(sycl::range<3>{(size_t)B, (size_t)A, (size_t)N}, [=](sycl::id<3> idx) {
      const std::int64_t bb = (std::int64_t)idx[0];
      const std::int64_t a = (std::int64_t)idx[1];
      const std::int64_t n = (std::int64_t)idx[2];
      const real_t bn = trans_dev[n];
      const real_t aval = scales_dev[a];
      const real_t inv_sqrt_a = real_t(1) / sycl::sqrt(aval);
      const real_t coeff = (db * da) / (Cpsi * aval * aval);
      real_t sum = 0;
      for (std::int64_t k = 0; k < N; ++k) {
        const real_t bk = trans_dev[k];
        const real_t x = (bk - bn) / aval;
        const real_t w = inv_sqrt_a * mexican_hat(x);
        const real_t c = cwt_dev[(bb * A + a) * N + k];
        sum += c * w;
      }
      terms_dev[(bb * A + a) * N + n] = sum * coeff;
    });
  });

  q.submit([=](sycl::handler &h) {
    h.parallel_for(sycl::range<2>{(size_t)B, (size_t)N}, [=](sycl::id<2> idx) {
      const std::int64_t bb = (std::int64_t)idx[0];
      const std::int64_t n = (std::int64_t)idx[1];
      real_t acc = 0;
      for (std::int64_t a = 0; a < A; ++a) acc += terms_dev[(bb * A + a) * N + n];
      out_dev[bb * N + n] = acc;
    });
  });
  q.wait();
  auto t3 = std::chrono::high_resolution_clock::now();

  q.memcpy(cwt.data(), cwt_dev, sizeof(real_t) * B * A * N);
  q.memcpy(out.data(), out_dev, sizeof(real_t) * B * N);
  q.wait();

  sycl::free(fx_dev, q);
  sycl::free(scales_dev, q);
  sycl::free(trans_dev, q);
  sycl::free(cwt_dev, q);
  sycl::free(out_dev, q);
  sycl::free(terms_dev, q);

  double fwd_wall_s = std::chrono::duration<double>(t1 - t0).count();
  double inv_wall_s = std::chrono::duration<double>(t3 - t2).count();

  RunResult r;
  r.mode = "single";
  r.N = N;
  r.A = A;
  r.B = B;
  r.devices = 1;
  r.queues = 1;
  r.tasks_per_dev = 1;
  r.tasks_total = 1;
  r.fwd_wall_s = fwd_wall_s;
  r.inv_wall_s = inv_wall_s;
  r.total_wall_s = fwd_wall_s + inv_wall_s;
  r.fwd_gflops = gflops_phase(B, A, N, fwd_wall_s);
  r.inv_gflops = gflops_phase(B, A, N, inv_wall_s);
  r.total_gflops = gflops_total(B, A, N, r.total_wall_s);
  r.rel_err = rel_err_l2(fx, out);
  r.cwt_all_finite = all_finite(cwt) ? 1 : 0;
  r.out_all_finite = all_finite(out) ? 1 : 0;
  return r;
}

int main(int argc, char **argv) {
  std::int64_t N = 4096;
  std::int64_t B = 1;
  std::string csv_path = "cwt_results.csv";

  auto need = [&](int &i, const char *name) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
    return std::string(argv[++i]);
  };

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--N") N = std::stoll(need(i, "--N"));
    else if (a == "--B") B = std::stoll(need(i, "--B"));
    else if (a == "--csv") csv_path = need(i, "--csv");
    else if (a == "--mode" || a == "--gpus" || a == "--sweep") (void)need(i, a.c_str());
    else throw std::runtime_error("Unknown arg: " + a);
  }

  auto r = run_once(N, B);
  std::cout << "\nmode=" << r.mode << " D=" << r.devices << " Q=" << r.queues
            << " tasks_total=" << r.tasks_total << "\n";
  std::cout << "  forward_wall_s=" << r.fwd_wall_s << "  GFLOP/s=" << r.fwd_gflops << "\n";
  std::cout << "  inverse_wall_s=" << r.inv_wall_s << "  GFLOP/s=" << r.inv_gflops << "\n";
  std::cout << "  total_wall_s=" << r.total_wall_s << "    GFLOP/s=" << r.total_gflops << "\n";
  std::cout << "  rel_err=" << r.rel_err << "  finite(cwt)=" << r.cwt_all_finite
            << "  finite(out)=" << r.out_all_finite << "\n";

  std::string impl = getenv_or("CWT_IMPL", "SYCL");
  std::string machine = getenv_or("CWT_MACHINE", "UnknownMachine");
  std::string backend = getenv_or("CWT_BACKEND", "UnknownBackend");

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
  if (need_header) {
    f << "implementation,machine,backend,N,B,A,devices,tasks_per_dev,tasks_total,"
         "fwd_wall_s,inv_wall_s,total_wall_s,fwd_gflops,inv_gflops,total_gflops,rel_err\n";
  }
  f << impl << "," << machine << "," << backend << "," << r.N << "," << r.B << "," << r.A
    << "," << r.devices << "," << r.tasks_per_dev << "," << r.tasks_total << ","
    << r.fwd_wall_s << "," << r.inv_wall_s << "," << r.total_wall_s << ","
    << r.fwd_gflops << "," << r.inv_gflops << "," << r.total_gflops << "," << r.rel_err
    << "\n";
  std::cout << "\nAppended CSV: " << csv_path << "\n";
  return 0;
}
