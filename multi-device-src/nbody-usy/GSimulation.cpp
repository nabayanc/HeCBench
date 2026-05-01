//==============================================================
// Copyright © 2020 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <chrono>

#include "GSimulation.hpp"

namespace {
struct Shard {
  int begin;
  int end;
};

int get_env_int(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (!value || !*value) return fallback;
  return std::max(1, std::atoi(value));
}

bool env_enabled(const char* name) {
  const char* value = std::getenv(name);
  return value && *value && std::strcmp(value, "0") != 0;
}

void apply_unisycl_iris_nbody_defaults() {
  if (!std::getenv("UNISYCL_IRIS_WRITEONLY_PTR_KERNELS")) {
    ::setenv("UNISYCL_IRIS_WRITEONLY_PTR_KERNELS", "none", 0);
  }
}

sycl::queue make_queue() {
  const char* mode = std::getenv("USY_HECBENCH_QUEUE_MODE");
#if defined(NBODY_USY_IRIS_TASKGRAPH) || defined(NBODY_USY_IRIS_TILED_TASKS)
  if (mode && std::strcmp(mode, "in_order") == 0) return sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}};
  return sycl::queue{};
#else
  if (mode && std::strcmp(mode, "default") == 0) return sycl::queue{};
  return sycl::queue{sycl::property_list{sycl::property::queue::in_order{}}};
#endif
}

double elapsed_s(std::chrono::steady_clock::time_point start,
                 std::chrono::steady_clock::time_point stop) {
  return std::chrono::duration<double>(stop - start).count();
}

std::vector<Shard> make_shards(int n, int tasks_total) {
  std::vector<Shard> shards;
  shards.reserve(tasks_total);
  int base = n / tasks_total;
  int rem = n % tasks_total;
  int begin = 0;
  for (int t = 0; t < tasks_total; ++t) {
    int count = base + (t < rem ? 1 : 0);
    int end = begin + count;
    if (count > 0) shards.push_back({begin, end});
    begin = end;
  }
  return shards;
}

RealType kinetic_energy(const std::vector<Particle>& particles) {
  RealType total = 0;
  for (const auto& p : particles) {
    total += p.mass * (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]);
  }
  return RealType(0.5) * total;
}
}  // namespace

/* Default Constructor for the GSimulation class which sets up the default
 * values for number of particles, number of integration steps, time steo and
 * sample frequency */
GSimulation::GSimulation() {
  std::cout << "==============================="
            << "\n";
  std::cout << " Initialize Gravity Simulation"
            << "\n";
  set_npart(16000);
  set_nsteps(10);
  set_tstep(0.1);
  set_sfreq(1);
}

/* Set the number of particles */
void GSimulation::SetNumberOfParticles(int N) { set_npart(N); }

/* Set the number of integration steps */
void GSimulation::SetNumberOfSteps(int N) { set_nsteps(N); }

/* Initialize the position of all the particles using random number generator
 * between 0 and 1.0 */
void GSimulation::InitPos() {
  std::mt19937 gen(42);
  std::uniform_real_distribution<RealType> unif_d(0, 1.0);

  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].pos[0] = unif_d(gen);
    particles_[i].pos[1] = unif_d(gen);
    particles_[i].pos[2] = unif_d(gen);
  }
}

/* Initialize the velocity of all the particles using random number generator
 * between -1.0 and 1.0 */
void GSimulation::InitVel() {
  std::mt19937 gen(42);
  std::uniform_real_distribution<RealType> unif_d(-1.0, 1.0);

  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].vel[0] = unif_d(gen) * 1.0e-3f;
    particles_[i].vel[1] = unif_d(gen) * 1.0e-3f;
    particles_[i].vel[2] = unif_d(gen) * 1.0e-3f;
  }
}

/* Initialize the acceleration of all the particles to 0 */
void GSimulation::InitAcc() {
  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].acc[0] = 0.f;
    particles_[i].acc[1] = 0.f;
    particles_[i].acc[2] = 0.f;
  }
}

/* Initialize the mass of all the particles using a random number generator
 * between 0 and 1 */
void GSimulation::InitMass() {
  RealType n = static_cast<RealType>(get_npart());
  std::mt19937 gen(42);
  std::uniform_real_distribution<RealType> unif_d(0.0, 1.0);

  for (int i = 0; i < get_npart(); ++i) {
    particles_[i].mass = n * unif_d(gen);
  }
}

/* This function does the simulation logic for Nbody */
void GSimulation::Start() {
  RealType dt = get_tstep();
  int n = get_npart();
  particles_.resize(n);

  InitPos();
  InitVel();
  InitAcc();
  InitMass();

#ifdef DEBUG
  PrintHeader();
#endif

  total_time_ = 0.;

  constexpr float kSofteningSquared = 1e-3f;
  constexpr float kG = 6.67259e-11f;
  double gflops = 1e-9 * ((11. + 18.) * n * n + n * 19.);
  int nf = 0;
  double av = 0.0, dev = 0.0;

  int logical_groups = get_env_int("NBODY_GPUS", 1);
  int tasks_per_dev = get_env_int("NBODY_TASKS_PER_DEV", 1);
  int tasks_total = std::max(logical_groups, logical_groups * tasks_per_dev);
#ifdef NBODY_USY_IRIS_TILED_TASKS
  tasks_total = std::max(logical_groups, tasks_total * get_env_int("NBODY_TILE_MULTIPLIER", 4));
#endif
  auto shards = make_shards(n, tasks_total);
  const bool trace_splits = env_enabled("USY_HECBENCH_TRACE_SPLITS");
  const bool trace_phases = env_enabled("USY_HECBENCH_TRACE_PHASES");

  apply_unisycl_iris_nbody_defaults();
  sycl::queue q = make_queue();
#ifdef NBODY_USY_IRIS_REPLICATED_SHARDS
  std::vector<Particle*> shard_buffers;
  shard_buffers.reserve(shards.size());
  try {
    for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
      Particle* p = sycl::malloc_device<Particle>(n, q);
      if (!p) throw std::runtime_error("malloc_device failed for replicated particle buffer");
      shard_buffers.push_back(p);
    }
  } catch (...) {
    for (Particle* p : shard_buffers) sycl::free(p, q);
    throw;
  }
#else
  Particle* p_curr = sycl::malloc_device<Particle>(n, q);
  if (!p_curr) throw std::runtime_error("malloc_device failed for particle buffer");
#ifdef NBODY_USY_IRIS_SPLIT_BUFFER
  Particle* p_next = sycl::malloc_device<Particle>(n, q);
  if (!p_next) {
    sycl::free(p_curr, q);
    throw std::runtime_error("malloc_device failed for next particle buffer");
  }
#endif
#endif

  std::cout << "# Devices            : " << logical_groups
            << " logical groups (abstract queue)\n";
#ifdef NBODY_USY_IRIS_REPLICATED_SHARDS
  std::cout << "# Task Variant       : replicated shard buffers\n";
#elif defined(NBODY_USY_IRIS_SPLIT_BUFFER)
  std::cout << "# Task Variant       : split-buffer shards\n";
#elif defined(NBODY_USY_IRIS_TILED_TASKS)
  std::cout << "# Task Variant       : in-place tiled shards\n";
#elif defined(NBODY_USY_IRIS_TASKGRAPH)
  std::cout << "# Task Variant       : in-place shards\n";
#endif
  std::cout << "# Tasks/Device        : " << tasks_per_dev << "\n";
  std::cout << "# Total Tasks         : " << shards.size() << "\n";
  if (trace_splits) {
    for (size_t i = 0; i < shards.size(); ++i) {
      std::cout << "# Shard " << i << " begin=" << shards[i].begin
                << " end=" << shards[i].end
                << " count=" << (shards[i].end - shards[i].begin) << "\n";
    }
  }

  double phase_upload_s = 0.0;
  double phase_submit_s = 0.0;
  double phase_gather_s = 0.0;
  double phase_wait_s = 0.0;
  double phase_d2h_s = 0.0;

  TimeInterval t0;
  auto phase_start = std::chrono::steady_clock::now();
#ifdef NBODY_USY_IRIS_REPLICATED_SHARDS
  phase_upload_s += 0.0;
#else
  q.memcpy(p_curr, particles_.data(), n * sizeof(Particle)).wait();
  phase_upload_s += elapsed_s(phase_start, std::chrono::steady_clock::now());
#endif

  int nsteps = get_nsteps();
  for (int s = 1; s <= nsteps; ++s) {
    TimeInterval ts0;
    phase_start = std::chrono::steady_clock::now();

    sycl::range<1> lws(256);
    phase_start = std::chrono::steady_clock::now();
#ifdef NBODY_USY_IRIS_REPLICATED_SHARDS
    for (Particle* p : shard_buffers) {
      q.memcpy(p, particles_.data(), n * sizeof(Particle));
    }
    phase_submit_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    q.wait();
    phase_upload_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
      const auto& shard = shards[shard_idx];
      int begin = shard.begin;
      int count = shard.end - shard.begin;
      Particle* p = shard_buffers[shard_idx];
      sycl::range<1> gws(((count + 255) / 256) * 256);
      q.submit([&](sycl::handler& h) {
        h.parallel_for<class compute_acceleration_replicated_shard>(
            sycl::nd_range<1>(gws, lws), [=](sycl::nd_item<1> item) {
              int local_i = item.get_global_id(0);
              if (local_i >= count) return;
              int i = begin + local_i;

              auto pi = p[i];
              RealType acc0 = pi.acc[0];
              RealType acc1 = pi.acc[1];
              RealType acc2 = pi.acc[2];
              for (int j = 0; j < n; j++) {
                auto pj = p[j];
                RealType dx = pj.pos[0] - pi.pos[0];
                RealType dy = pj.pos[1] - pi.pos[1];
                RealType dz = pj.pos[2] - pi.pos[2];
                RealType distance_sqr = dx * dx + dy * dy + dz * dz + kSofteningSquared;
                RealType distance_inv = 1.0f / sycl::sqrt(distance_sqr);

                acc0 += dx * kG * pj.mass * distance_inv * distance_inv * distance_inv;
                acc1 += dy * kG * pj.mass * distance_inv * distance_inv * distance_inv;
                acc2 += dz * kG * pj.mass * distance_inv * distance_inv * distance_inv;
              }
              pi.acc[0] = acc0;
              pi.acc[1] = acc1;
              pi.acc[2] = acc2;
              p[i] = pi;
            });
      });
    }
    phase_submit_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    q.wait();
    phase_wait_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
      const auto& shard = shards[shard_idx];
      int begin = shard.begin;
      int count = shard.end - shard.begin;
      Particle* p = shard_buffers[shard_idx];
      sycl::range<1> gws(((count + 255) / 256) * 256);
      q.submit([&](sycl::handler& h) {
        h.parallel_for<class update_velocity_position_replicated_shard>(
            sycl::nd_range<1>(gws, lws), [=](sycl::nd_item<1> item) {
              int local_i = item.get_global_id(0);
              if (local_i >= count) return;
              int i = begin + local_i;

              auto pi = p[i];
              pi.vel[0] += pi.acc[0] * dt;
              pi.vel[1] += pi.acc[1] * dt;
              pi.vel[2] += pi.acc[2] * dt;
              pi.pos[0] += pi.vel[0] * dt;
              pi.pos[1] += pi.vel[1] * dt;
              pi.pos[2] += pi.vel[2] * dt;
              pi.acc[0] = 0.f;
              pi.acc[1] = 0.f;
              pi.acc[2] = 0.f;
              p[i] = pi;
            });
      });
    }
    phase_submit_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    q.wait();
    phase_wait_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    auto gather_start = std::chrono::steady_clock::now();
    for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
      const auto& shard = shards[shard_idx];
      int begin = shard.begin;
      int count = shard.end - shard.begin;
      Particle* p = shard_buffers[shard_idx];
      q.memcpy(particles_.data() + begin, p + begin, count * sizeof(Particle));
    }
    phase_submit_s += elapsed_s(gather_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    q.wait();
    auto gather_done = std::chrono::steady_clock::now();
    phase_d2h_s += elapsed_s(phase_start, gather_done);
    phase_gather_s += elapsed_s(gather_start, gather_done);
#elif defined(NBODY_USY_IRIS_SPLIT_BUFFER)
    for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
      const auto& shard = shards[shard_idx];
      int begin = shard.begin;
      int count = shard.end - shard.begin;
      const Particle* in = p_curr;
      Particle* out = p_next;
      sycl::range<1> gws(((count + 255) / 256) * 256);
      q.submit([&](sycl::handler& h) {
        h.parallel_for<class compute_acceleration_shard>(
            sycl::nd_range<1>(gws, lws), [=](sycl::nd_item<1> item) {
              int local_i = item.get_global_id(0);
              if (local_i >= count) return;
              int i = begin + local_i;

              auto pi = in[i];
              RealType acc0 = pi.acc[0];
              RealType acc1 = pi.acc[1];
              RealType acc2 = pi.acc[2];
              for (int j = 0; j < n; j++) {
                auto pj = in[j];
                RealType dx = pj.pos[0] - pi.pos[0];
                RealType dy = pj.pos[1] - pi.pos[1];
                RealType dz = pj.pos[2] - pi.pos[2];
                RealType distance_sqr = dx * dx + dy * dy + dz * dz + kSofteningSquared;
                RealType distance_inv = 1.0f / sycl::sqrt(distance_sqr);

                acc0 += dx * kG * pj.mass * distance_inv * distance_inv * distance_inv;
                acc1 += dy * kG * pj.mass * distance_inv * distance_inv * distance_inv;
                acc2 += dz * kG * pj.mass * distance_inv * distance_inv * distance_inv;
              }

              pi.vel[0] += acc0 * dt;
              pi.vel[1] += acc1 * dt;
              pi.vel[2] += acc2 * dt;
              pi.pos[0] += pi.vel[0] * dt;
              pi.pos[1] += pi.vel[1] * dt;
              pi.pos[2] += pi.vel[2] * dt;
              pi.acc[0] = 0.f;
              pi.acc[1] = 0.f;
              pi.acc[2] = 0.f;
              out[i].pos[0] = pi.pos[0];
              out[i].pos[1] = pi.pos[1];
              out[i].pos[2] = pi.pos[2];
              out[i].vel[0] = pi.vel[0];
              out[i].vel[1] = pi.vel[1];
              out[i].vel[2] = pi.vel[2];
              out[i].acc[0] = 0.f;
              out[i].acc[1] = 0.f;
              out[i].acc[2] = 0.f;
              out[i].mass = pi.mass;
            });
      });
    }
    phase_submit_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    q.wait();
    auto gather_done = std::chrono::steady_clock::now();
    phase_wait_s += elapsed_s(phase_start, gather_done);
    phase_gather_s += elapsed_s(phase_start, gather_done);
    std::swap(p_curr, p_next);
#else
    for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
      const auto& shard = shards[shard_idx];
      int begin = shard.begin;
      int count = shard.end - shard.begin;
      Particle* p = p_curr;
      sycl::range<1> gws(((count + 255) / 256) * 256);
      q.submit([&](sycl::handler& h) {
        h.parallel_for<class compute_acceleration_shard>(
            sycl::nd_range<1>(gws, lws), [=](sycl::nd_item<1> item) {
              int local_i = item.get_global_id(0);
              if (local_i >= count) return;
              int i = begin + local_i;

              auto pi = p[i];
              RealType acc0 = pi.acc[0];
              RealType acc1 = pi.acc[1];
              RealType acc2 = pi.acc[2];
              for (int j = 0; j < n; j++) {
                auto pj = p[j];
                RealType dx = pj.pos[0] - pi.pos[0];
                RealType dy = pj.pos[1] - pi.pos[1];
                RealType dz = pj.pos[2] - pi.pos[2];
                RealType distance_sqr = dx * dx + dy * dy + dz * dz + kSofteningSquared;
                RealType distance_inv = 1.0f / sycl::sqrt(distance_sqr);

                acc0 += dx * kG * pj.mass * distance_inv * distance_inv * distance_inv;
                acc1 += dy * kG * pj.mass * distance_inv * distance_inv * distance_inv;
                acc2 += dz * kG * pj.mass * distance_inv * distance_inv * distance_inv;
              }
              pi.acc[0] = acc0;
              pi.acc[1] = acc1;
              pi.acc[2] = acc2;
              p[i] = pi;
            });
      });
    }

    q.wait();

    for (size_t shard_idx = 0; shard_idx < shards.size(); ++shard_idx) {
      const auto& shard = shards[shard_idx];
      const int begin = shard.begin;
      const int count = shard.end - shard.begin;
      Particle* p = p_curr;
      sycl::range<1> gws(((count + 255) / 256) * 256);
      q.submit([&](sycl::handler& h) {
        h.parallel_for<class update_velocity_position_shard>(
            sycl::nd_range<1>(gws, lws), [=](sycl::nd_item<1> item) {
              int local_i = item.get_global_id(0);
              if (local_i >= count) return;
              int i = begin + local_i;

              auto pi = p[i];
              pi.vel[0] += pi.acc[0] * dt;
              pi.vel[1] += pi.acc[1] * dt;
              pi.vel[2] += pi.acc[2] * dt;
              pi.pos[0] += pi.vel[0] * dt;
              pi.pos[1] += pi.vel[1] * dt;
              pi.pos[2] += pi.vel[2] * dt;
              pi.acc[0] = 0.f;
              pi.acc[1] = 0.f;
              pi.acc[2] = 0.f;
              p[i] = pi;
            });
      });
    }
    phase_submit_s += elapsed_s(phase_start, std::chrono::steady_clock::now());

    phase_start = std::chrono::steady_clock::now();
    q.wait();
    auto gather_done = std::chrono::steady_clock::now();
    phase_wait_s += elapsed_s(phase_start, gather_done);
    phase_gather_s += elapsed_s(phase_start, gather_done);
#endif

    double elapsed_seconds = ts0.Elapsed();
    if ((s % get_sfreq()) == 0) {
      nf += 1;
#ifdef DEBUG
      std::cout << " " << std::left << std::setw(8) << s << std::left
                << std::setprecision(5) << std::setw(8) << s * get_tstep()
                << std::left << std::setprecision(5) << std::setw(12)
                << kenergy_ << std::left << std::setprecision(5)
                << std::setw(12) << elapsed_seconds << std::left
                << std::setprecision(5) << std::setw(12)
                << gflops * get_sfreq() / elapsed_seconds << "\n";
#endif
      if (nf > 2) {
        av += gflops * get_sfreq() / elapsed_seconds;
        dev += gflops * get_sfreq() * gflops * get_sfreq() /
               (elapsed_seconds * elapsed_seconds);
      }
    }
  }

  auto gather_start = std::chrono::steady_clock::now();
  auto d2h_start = gather_start;
#ifndef NBODY_USY_IRIS_REPLICATED_SHARDS
  q.memcpy(particles_.data(), p_curr, n * sizeof(Particle)).wait();
#endif
  auto d2h_stop = std::chrono::steady_clock::now();
  phase_d2h_s += elapsed_s(d2h_start, d2h_stop);
  phase_gather_s += elapsed_s(gather_start, d2h_stop);

  kenergy_ = kinetic_energy(particles_);
  total_time_ = t0.Elapsed();
  total_flops_ = gflops * get_nsteps();
  av /= (double)(nf - 2);
  dev = std::sqrt(dev / (double)(nf - 2) - av * av);

  std::cout << "\n";
  std::cout << "# Total Energy        : " << kenergy_ << "\n";
  std::cout << "# Total Time (s)      : " << total_time_ << "\n";
  std::cout << "# Average Performance : " << av << " +- " << dev << "\n";
  if (trace_phases) {
    std::cout << "# Phase upload_s      : " << phase_upload_s << "\n";
    std::cout << "# Phase submit_s      : " << phase_submit_s << "\n";
    std::cout << "# Phase gather_s      : " << phase_gather_s << "\n";
    std::cout << "# Phase wait_s        : " << phase_wait_s << "\n";
    std::cout << "# Phase d2h_s         : " << phase_d2h_s << "\n";
  }
  std::cout << "===============================\n";

#ifdef NBODY_USY_IRIS_REPLICATED_SHARDS
  for (Particle* p : shard_buffers) sycl::free(p, q);
#else
  sycl::free(p_curr, q);
#ifdef NBODY_USY_IRIS_SPLIT_BUFFER
  sycl::free(p_next, q);
#endif
#endif
}

#ifdef DEBUG
/* Print the headers for the output */
void GSimulation::PrintHeader() {
  std::cout << " nPart = " << get_npart() << "; "
            << "nSteps = " << get_nsteps() << "; "
            << "dt = " << get_tstep() << "\n";

  std::cout << "------------------------------------------------"
            << "\n";
  std::cout << " " << std::left << std::setw(8) << "s" << std::left
            << std::setw(8) << "dt" << std::left << std::setw(12) << "kenergy"
            << std::left << std::setw(12) << "time (s)" << std::left
            << std::setw(12) << "GFLOPS"
            << "\n";
  std::cout << "------------------------------------------------"
            << "\n";
}
#endif
