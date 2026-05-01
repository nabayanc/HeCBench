// cwt.cpp
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <stdexcept>
#include <cctype>
#include <cstring>
#include <limits>
#include <cstdlib>

using real_t = double;

static std::string getenv_or(const char* name, const char* def) {
  const char* v = std::getenv(name);
  if (!v || std::string(v).empty()) return std::string(def);
  return std::string(v);
}

static bool env_enabled(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && std::strcmp(v, "0") != 0;
}

static double elapsed_s(std::chrono::steady_clock::time_point start,
                        std::chrono::steady_clock::time_point stop) {
  return std::chrono::duration<double>(stop - start).count();
}

static inline real_t mexican_hat(real_t x) {
  const real_t x2 = x * x;
  return (real_t(1) - x2) * sycl::exp(real_t(-0.5) * x2);
}

struct Task { std::int64_t a0, a1; int qi; };

static std::vector<real_t> linspace(real_t lo, real_t hi, std::int64_t n) {
  std::vector<real_t> v(n);
  if (n <= 1) { if (n == 1) v[0] = lo; return v; }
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
  std::int64_t rem  = A % tasks_total;

  std::vector<Task> tasks;
  tasks.reserve(tasks_total);

  std::int64_t a = 0;
  for (int i = 0; i < tasks_total; ++i) {
    std::int64_t cnt = base + (i < rem ? 1 : 0);
    Task t;
    t.a0 = a;
    t.a1 = a + cnt;
    t.qi = (D > 0) ? (i % D) : 0;
    a = t.a1;
    tasks.push_back(t);
  }
  return tasks;
}

static std::vector<std::vector<Task>> group_tasks_by_device(const std::vector<Task>& tasks, int D) {
  std::vector<std::vector<Task>> grouped(D);
  for (const auto& t : tasks) grouped[t.qi].push_back(t);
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

static bool all_finite(const std::vector<real_t>& v) {
  for (real_t x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

static double rel_err_l2(const std::vector<real_t>& fx, const std::vector<real_t>& out) {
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

static RunResult run_once(std::int64_t N, std::int64_t B, int use_gpus, int tasks_per_dev, bool conventional_multi_queue) {
  std::vector<sycl::device> gpus;
  int D_all = 1;
  int D = 1;

  std::int64_t A = N;

  // Host inputs (match PyTorch)
  std::vector<real_t> fx1 = build_test_signal(N);
  std::vector<real_t> fx(B * N);
  for (std::int64_t b = 0; b < B; ++b) std::copy(fx1.begin(), fx1.end(), fx.begin() + b * N);

  std::vector<real_t> scales = linspace(real_t(0.01), real_t(0.10), A);
  std::vector<real_t> trans  = linspace(real_t(-1.0), real_t(1.0), N);

  const real_t dt = trans[1] - trans[0];
  const real_t db = trans[1] - trans[0];
  const real_t da = (A > 1) ? (scales[1] - scales[0]) : real_t(0);
  const real_t Cpsi = real_t(2) * real_t(M_PI) / real_t(3);

  std::vector<sycl::queue> queues;
  int Q = 1;

  if (conventional_multi_queue) {
    gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (gpus.empty()) throw std::runtime_error("No SYCL GPU devices found.");

    D_all = (int)gpus.size();
    D = (use_gpus <= 0) ? D_all : std::min(use_gpus, D_all);
    if (D <= 0) throw std::runtime_error("No devices selected.");

    Q = D;
    queues.reserve(Q);
    for (int i = 0; i < Q; ++i) queues.emplace_back(gpus[i]);
  } else {
#ifdef CWT_USY_IRIS_TASKGRAPH
    const char* mode = std::getenv("USY_HECBENCH_QUEUE_MODE");
    if (mode && std::string(mode) == "in_order") {
      queues.emplace_back(sycl::property_list{sycl::property::queue::in_order{}});
    } else {
      queues.emplace_back();
    }
#else
    queues.emplace_back(sycl::property_list{sycl::property::queue::in_order{}});
#endif
  }

  int logical_task_groups = conventional_multi_queue ? D : std::max(1, use_gpus);
  int tasks_total_req = std::max(logical_task_groups, tasks_per_dev * logical_task_groups);
  std::vector<Task> tasks = make_tasks_assign_devices(A, tasks_total_req, D);
  auto tasks_by_dev = group_tasks_by_device(tasks, D);

  std::vector<real_t> cwt(B * A * N);
  std::vector<real_t> out(B * N, real_t(0));
  const bool trace_phases = env_enabled("USY_HECBENCH_TRACE_PHASES");
  double phase_input_upload_s = 0.0;
  double phase_forward_wait_s = 0.0;
  double phase_forward_copyback_s = 0.0;
  double phase_cwt_upload_s = 0.0;
  double phase_inverse_wait_s = 0.0;
  double phase_inverse_copyback_s = 0.0;

  // Per-(queue/device) USM inputs
  struct Buf { real_t *fx=nullptr, *scales=nullptr, *trans=nullptr, *cwt=nullptr; };
  std::vector<Buf> bufs(Q);

  for (int qi = 0; qi < Q; ++qi) {
    auto &q = queues[qi];
    bufs[qi].fx     = sycl::malloc_device<real_t>(B * N, q);
    bufs[qi].scales = sycl::malloc_device<real_t>(A, q);
    bufs[qi].trans  = sycl::malloc_device<real_t>(N, q);
    if (!bufs[qi].fx || !bufs[qi].scales || !bufs[qi].trans) throw std::runtime_error("malloc_device failed");

    auto upload_start = std::chrono::steady_clock::now();
    q.memcpy(bufs[qi].fx, fx.data(), sizeof(real_t) * B * N);
    q.memcpy(bufs[qi].scales, scales.data(), sizeof(real_t) * A);
    q.memcpy(bufs[qi].trans, trans.data(), sizeof(real_t) * N);
    phase_input_upload_s += elapsed_s(upload_start, std::chrono::steady_clock::now());
  }
  for (int qi = 0; qi < Q; ++qi) {
    auto wait_start = std::chrono::steady_clock::now();
    queues[qi].wait();
    phase_forward_wait_s += elapsed_s(wait_start, std::chrono::steady_clock::now());
  }

  // ---------------- Forward ----------------
  auto t0 = std::chrono::high_resolution_clock::now();

  if (conventional_multi_queue) {
    struct Pending { int dev; std::int64_t a0, a1; real_t* out_dev; };
    std::vector<Pending> pend;
    pend.reserve(tasks.size());

    for (int dev = 0; dev < D; ++dev) {
      auto &q = queues[dev];
      auto &b = bufs[dev];

      real_t* fx_dev = b.fx;
      real_t* scales_dev = b.scales;
      real_t* trans_dev = b.trans;

      for (const auto &task : tasks_by_dev[dev]) {
        const std::int64_t a0 = task.a0, a1 = task.a1;
        const std::int64_t a_count = a1 - a0;

        real_t* out_dev = sycl::malloc_device<real_t>(B * a_count * N, q);
        if (!out_dev) throw std::runtime_error("malloc_device out_dev failed");

        sycl::range<3> global{(size_t)B, (size_t)a_count, (size_t)N};
        q.submit([=](sycl::handler &h) {
          h.parallel_for(global, [=](sycl::id<3> idx) {
            const std::int64_t bb = (std::int64_t)idx[0];
            const std::int64_t a_local = (std::int64_t)idx[1];
            const std::int64_t n = (std::int64_t)idx[2];

            const std::int64_t a_idx = a0 + a_local;
            const real_t aval = scales_dev[a_idx];
            const real_t inv_sqrt_a = real_t(1) / sycl::sqrt(aval);
            const real_t tn = trans_dev[n];

            real_t sum = 0;
            for (std::int64_t k = 0; k < N; ++k) {
              const real_t tk = trans_dev[k];
              const real_t x = (tk - tn) / aval;
              const real_t w = inv_sqrt_a * mexican_hat(x);
              sum += fx_dev[bb * N + k] * w;
            }
            out_dev[(bb * a_count + a_local) * N + n] = sum * dt;
          });
        });

        pend.push_back({dev, a0, a1, out_dev});
      }
    }

    for (int dev = 0; dev < D; ++dev) {
      auto wait_start = std::chrono::steady_clock::now();
      queues[dev].wait();
      phase_forward_wait_s += elapsed_s(wait_start, std::chrono::steady_clock::now());
    }

    for (const auto &p : pend) {
      auto &q = queues[p.dev];
      const std::int64_t a0 = p.a0, a1 = p.a1;
      const std::int64_t a_count = a1 - a0;

      for (std::int64_t bb = 0; bb < B; ++bb) {
        real_t *dst = cwt.data() + (bb * A + a0) * N;
        const real_t *src = p.out_dev + (bb * a_count) * N;
        auto copy_start = std::chrono::steady_clock::now();
        q.memcpy(dst, src, sizeof(real_t) * a_count * N).wait();
        phase_forward_copyback_s += elapsed_s(copy_start, std::chrono::steady_clock::now());
      }
      sycl::free(p.out_dev, q);
    }
  } else {
    auto &q = queues[0];
    auto &b = bufs[0];
    real_t* fx_dev = b.fx;
    real_t* scales_dev = b.scales;
    real_t* trans_dev = b.trans;

    struct Pending { std::int64_t a0,a1; real_t* out_dev; };
    std::vector<Pending> pend;
    pend.reserve(tasks.size());

    for (const auto &task : tasks) {
      const std::int64_t a0 = task.a0, a1 = task.a1;
      const std::int64_t a_count = a1 - a0;

      real_t* out_dev = sycl::malloc_device<real_t>(B * a_count * N, q);
      if (!out_dev) throw std::runtime_error("malloc_device out_dev failed");

      sycl::range<3> global{(size_t)B, (size_t)a_count, (size_t)N};
      q.submit([=](sycl::handler &h) {
        h.parallel_for(global, [=](sycl::id<3> idx) {
          const std::int64_t bb = (std::int64_t)idx[0];
          const std::int64_t a_local = (std::int64_t)idx[1];
          const std::int64_t n = (std::int64_t)idx[2];

          const std::int64_t a_idx = a0 + a_local;
          const real_t aval = scales_dev[a_idx];
          const real_t inv_sqrt_a = real_t(1) / sycl::sqrt(aval);
          const real_t tn = trans_dev[n];

          real_t sum = 0;
          for (std::int64_t k = 0; k < N; ++k) {
            const real_t tk = trans_dev[k];
            const real_t x = (tk - tn) / aval;
            const real_t w = inv_sqrt_a * mexican_hat(x);
            sum += fx_dev[bb * N + k] * w;
          }
          out_dev[(bb * a_count + a_local) * N + n] = sum * dt;
        });
      });

      pend.push_back({a0,a1,out_dev});
    }

    auto wait_start = std::chrono::steady_clock::now();
    q.wait();
    phase_forward_wait_s += elapsed_s(wait_start, std::chrono::steady_clock::now());
    for (const auto &p : pend) {
      const std::int64_t a0 = p.a0, a1 = p.a1;
      const std::int64_t a_count = a1 - a0;
      for (std::int64_t bb = 0; bb < B; ++bb) {
        real_t *dst = cwt.data() + (bb * A + a0) * N;
        const real_t *src = p.out_dev + (bb * a_count) * N;
        auto copy_start = std::chrono::steady_clock::now();
        q.memcpy(dst, src, sizeof(real_t) * a_count * N).wait();
        phase_forward_copyback_s += elapsed_s(copy_start, std::chrono::steady_clock::now());
      }
      sycl::free(p.out_dev, q);
    }
  }

  auto t1 = std::chrono::high_resolution_clock::now();
  double fwd_wall_s = std::chrono::duration<double>(t1 - t0).count();

  // ---------------- Make CWT resident for inverse ----------------
  // Upload full CWT once per queue/device to avoid per-task shard copies.
  for (int qi = 0; qi < Q; ++qi) {
    auto &q = queues[qi];
    bufs[qi].cwt = sycl::malloc_device<real_t>(B * A * N, q);
    if (!bufs[qi].cwt) throw std::runtime_error("malloc_device cwt failed");
    auto upload_start = std::chrono::steady_clock::now();
    q.memcpy(bufs[qi].cwt, cwt.data(), sizeof(real_t) * B * A * N);
    phase_cwt_upload_s += elapsed_s(upload_start, std::chrono::steady_clock::now());
  }
  for (int qi = 0; qi < Q; ++qi) {
    auto wait_start = std::chrono::steady_clock::now();
    queues[qi].wait();
    phase_inverse_wait_s += elapsed_s(wait_start, std::chrono::steady_clock::now());
  }

  // ---------------- Inverse ----------------
  auto t2 = std::chrono::high_resolution_clock::now();

  if (conventional_multi_queue) {
    std::vector<std::vector<real_t>> out_partials(D, std::vector<real_t>(B * N, real_t(0)));

    for (int dev = 0; dev < D; ++dev) {
      auto &q = queues[dev];
      auto &b = bufs[dev];

      real_t* scales_dev = b.scales;
      real_t* trans_dev  = b.trans;
      real_t* cwt_dev_full = b.cwt;

      real_t* out_part_dev = sycl::malloc_device<real_t>(B * N, q);
      if (!out_part_dev) throw std::runtime_error("malloc_device out_part_dev failed");
      sycl::event previous_reduce = q.memset(out_part_dev, 0, sizeof(real_t) * B * N);
      std::vector<real_t*> out_terms_to_free;
      out_terms_to_free.reserve(tasks_by_dev[dev].size());

      // Two-stage inverse: first compute per-scale contributions in parallel,
      // then reduce them for this task into the device-local output vector.
      for (const auto &task : tasks_by_dev[dev]) {
        const std::int64_t a0 = task.a0, a1 = task.a1;
        const std::int64_t a_count = a1 - a0;

        real_t* out_terms_dev = sycl::malloc_device<real_t>(B * a_count * N, q);
        if (!out_terms_dev) throw std::runtime_error("malloc_device out_terms_dev failed");

        sycl::range<3> global_terms{(size_t)B, (size_t)a_count, (size_t)N};
        sycl::event terms_event = q.submit([=](sycl::handler &h) {
          h.parallel_for(global_terms, [=](sycl::id<3> idx) {
            const std::int64_t bb      = (std::int64_t)idx[0];
            const std::int64_t a_local = (std::int64_t)idx[1];
            const std::int64_t n       = (std::int64_t)idx[2];

            const real_t bn = trans_dev[n];
            const std::int64_t a_idx = a0 + a_local;
            const real_t aval = scales_dev[a_idx];
            const real_t inv_sqrt_a = real_t(1) / sycl::sqrt(aval);
            const real_t coeff = (db * da) / (Cpsi * aval * aval);

            real_t sum = 0;
            for (std::int64_t k = 0; k < N; ++k) {
              const real_t bk = trans_dev[k];
              const real_t x  = (bk - bn) / aval;
              const real_t w  = inv_sqrt_a * mexican_hat(x);
              const real_t c  = cwt_dev_full[(bb * A + a_idx) * N + k];
              sum += c * w;
            }
            out_terms_dev[(bb * a_count + a_local) * N + n] = sum * coeff;
          });
        });

        sycl::range<2> global_reduce{(size_t)B, (size_t)N};
        sycl::event reduce_event = q.submit([=](sycl::handler &h) {
          h.depends_on(terms_event);
          h.depends_on(previous_reduce);
          h.parallel_for(global_reduce, [=](sycl::id<2> idx) {
            const std::int64_t bb = (std::int64_t)idx[0];
            const std::int64_t n  = (std::int64_t)idx[1];

            real_t acc_task = 0;
            for (std::int64_t a_local = 0; a_local < a_count; ++a_local) {
              acc_task += out_terms_dev[(bb * a_count + a_local) * N + n];
            }

            out_part_dev[bb * N + n] += acc_task;
          });
        });

        previous_reduce = reduce_event;
        out_terms_to_free.push_back(out_terms_dev);
      }

      auto wait_start = std::chrono::steady_clock::now();
      previous_reduce.wait();
      phase_inverse_wait_s += elapsed_s(wait_start, std::chrono::steady_clock::now());
      for (auto* ptr : out_terms_to_free) sycl::free(ptr, q);
      auto copy_start = std::chrono::steady_clock::now();
      q.memcpy(out_partials[dev].data(), out_part_dev, sizeof(real_t) * B * N).wait();
      phase_inverse_copyback_s += elapsed_s(copy_start, std::chrono::steady_clock::now());
      sycl::free(out_part_dev, q);
    }

    std::fill(out.begin(), out.end(), real_t(0));
    for (int dev = 0; dev < D; ++dev) {
      for (std::int64_t i = 0; i < B * N; ++i) out[i] += out_partials[dev][i];
    }
  } else {
    auto &q = queues[0];
    auto &b = bufs[0];

    real_t* scales_dev = b.scales;
    real_t* trans_dev  = b.trans;
    real_t* cwt_dev_full = b.cwt;

    real_t* out_dev = sycl::malloc_device<real_t>(B * N, q);
    if (!out_dev) throw std::runtime_error("malloc_device out_dev failed");
    sycl::event previous_reduce = q.memset(out_dev, 0, sizeof(real_t) * B * N);
    std::vector<real_t*> out_terms_to_free;
    out_terms_to_free.reserve(tasks.size());

    // Two-stage inverse: first compute per-scale contributions in parallel,
    // then reduce them for this task into the final device output vector.
    for (const auto &task : tasks) {
      const std::int64_t a0 = task.a0, a1 = task.a1;
      const std::int64_t a_count = a1 - a0;

      real_t* out_terms_dev = sycl::malloc_device<real_t>(B * a_count * N, q);
      if (!out_terms_dev) throw std::runtime_error("malloc_device out_terms_dev failed");

      sycl::range<3> global_terms{(size_t)B, (size_t)a_count, (size_t)N};
      sycl::event terms_event = q.submit([=](sycl::handler &h) {
        h.parallel_for(global_terms, [=](sycl::id<3> idx) {
          const std::int64_t bb      = (std::int64_t)idx[0];
          const std::int64_t a_local = (std::int64_t)idx[1];
          const std::int64_t n       = (std::int64_t)idx[2];

          const real_t bn = trans_dev[n];
          const std::int64_t a_idx = a0 + a_local;
          const real_t aval = scales_dev[a_idx];
          const real_t inv_sqrt_a = real_t(1) / sycl::sqrt(aval);
          const real_t coeff = (db * da) / (Cpsi * aval * aval);

          real_t sum = 0;
          for (std::int64_t k = 0; k < N; ++k) {
            const real_t bk = trans_dev[k];
            const real_t x  = (bk - bn) / aval;
            const real_t w  = inv_sqrt_a * mexican_hat(x);
            const real_t c  = cwt_dev_full[(bb * A + a_idx) * N + k];
            sum += c * w;
          }
          out_terms_dev[(bb * a_count + a_local) * N + n] = sum * coeff;
        });
      });

      sycl::range<2> global_reduce{(size_t)B, (size_t)N};
      sycl::event reduce_event = q.submit([=](sycl::handler &h) {
        h.depends_on(terms_event);
        h.depends_on(previous_reduce);
        h.parallel_for(global_reduce, [=](sycl::id<2> idx) {
          const std::int64_t bb = (std::int64_t)idx[0];
          const std::int64_t n  = (std::int64_t)idx[1];

          real_t acc_task = 0;
          for (std::int64_t a_local = 0; a_local < a_count; ++a_local) {
            acc_task += out_terms_dev[(bb * a_count + a_local) * N + n];
          }

          out_dev[bb * N + n] += acc_task;
        });
      });

      previous_reduce = reduce_event;
      out_terms_to_free.push_back(out_terms_dev);
    }
    auto wait_start = std::chrono::steady_clock::now();
    previous_reduce.wait();
    phase_inverse_wait_s += elapsed_s(wait_start, std::chrono::steady_clock::now());
    for (auto* ptr : out_terms_to_free) sycl::free(ptr, q);
    auto copy_start = std::chrono::steady_clock::now();
    q.memcpy(out.data(), out_dev, sizeof(real_t) * B * N).wait();
    phase_inverse_copyback_s += elapsed_s(copy_start, std::chrono::steady_clock::now());
    sycl::free(out_dev, q);
  }

  auto t3 = std::chrono::high_resolution_clock::now();
  double inv_wall_s = std::chrono::duration<double>(t3 - t2).count();

  // Cleanup shared inputs
  for (int qi = 0; qi < Q; ++qi) {
    sycl::free(bufs[qi].fx, queues[qi]);
    sycl::free(bufs[qi].scales, queues[qi]);
    sycl::free(bufs[qi].trans, queues[qi]);
    sycl::free(bufs[qi].cwt, queues[qi]);
  }

  double rel_err = rel_err_l2(fx, out);

  RunResult r;
  r.mode = conventional_multi_queue ? "conventional" : "unisycl";
  r.N = N; r.A = A; r.B = B;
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
  if (trace_phases) {
    std::cout << "# Phase input_upload_s   : " << phase_input_upload_s << "\n";
    std::cout << "# Phase forward_wait_s   : " << phase_forward_wait_s << "\n";
    std::cout << "# Phase forward_copy_s   : " << phase_forward_copyback_s << "\n";
    std::cout << "# Phase cwt_upload_s     : " << phase_cwt_upload_s << "\n";
    std::cout << "# Phase inverse_wait_s   : " << phase_inverse_wait_s << "\n";
    std::cout << "# Phase inverse_copy_s   : " << phase_inverse_copyback_s << "\n";
  }
  return r;
}

int main(int argc, char **argv) {
  std::string mode = "conventional"; // conventional | unisycl
  std::int64_t N = 4096;
  std::int64_t B = 1;
  int gpus = 0;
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

  // Parse sweep list
  std::vector<int> tpd_list;
  {
    size_t pos = 0;
    while (pos < sweep.size()) {
      size_t comma = sweep.find(',', pos);
      std::string tok = (comma == std::string::npos) ? sweep.substr(pos) : sweep.substr(pos, comma - pos);
      tok.erase(std::remove_if(tok.begin(), tok.end(), [](unsigned char c){ return std::isspace(c); }), tok.end());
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

  std::string impl    = getenv_or("CWT_IMPL", "SYCL");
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
      << r.rel_err
      << "\n";
  }
  std::cout << "\nAppended CSV: " << csv_path << "\n";
  return 0;
}
