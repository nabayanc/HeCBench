//==============================================================
// Copyright © 2020 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#include <cuda.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include "GSimulation.hpp"
#include "GSimulationKernels.hpp"

namespace {
struct Shard {
  int begin;
  int end;
  int dev;
};

int get_env_int(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (!value || !*value) return fallback;
  return std::max(1, std::atoi(value));
}

std::vector<Shard> make_shards(int n, int tasks_total, int devs) {
  std::vector<Shard> shards;
  shards.reserve(tasks_total);
  int base = n / tasks_total;
  int rem = n % tasks_total;
  int begin = 0;
  for (int t = 0; t < tasks_total; ++t) {
    int count = base + (t < rem ? 1 : 0);
    int end = begin + count;
    if (count > 0) shards.push_back({begin, end, t % devs});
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
  // allocate particles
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
  // prevents explosion in the case the particles are really close to each other
  constexpr float kG = 6.67259e-11f;
  double gflops = 1e-9 * ((11. + 18.) * n * n + n * 19.);
  int nf = 0;
  double av = 0.0, dev = 0.0;
  int device_count = 0;
  cudaGetDeviceCount(&device_count);
  if (device_count <= 0) {
    throw std::runtime_error("No CUDA devices found.");
  }

  int requested_gpus = get_env_int("NBODY_GPUS", device_count);
  int tasks_per_dev = get_env_int("NBODY_TASKS_PER_DEV", 1);
  int devs = std::min(requested_gpus, device_count);
  int tasks_total = std::max(devs, devs * tasks_per_dev);
  auto shards = make_shards(n, tasks_total, devs);

  std::vector<std::vector<Shard>> shards_by_dev(devs);
  for (const auto& shard : shards) shards_by_dev[shard.dev].push_back(shard);

  struct DevState {
    Particle* p = nullptr;
    cudaStream_t stream = nullptr;
  };
  std::vector<DevState> states(devs);

  for (int d = 0; d < devs; ++d) {
    cudaSetDevice(d);
    cudaStreamCreate(&states[d].stream);
    cudaMalloc((void**)&states[d].p, sizeof(Particle) * n);
  }

  std::cout << "# Devices            : " << devs << "\n";
  std::cout << "# Tasks/Device        : " << tasks_per_dev << "\n";
  std::cout << "# Total Tasks         : " << shards.size() << "\n";

  TimeInterval t0;
  int nsteps = get_nsteps();
  // Looping across integration steps
  for (int s = 1; s <= nsteps; ++s) {
    TimeInterval ts0;

    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      cudaMemcpyAsync(states[d].p, particles_.data(), sizeof(Particle) * n,
                      cudaMemcpyHostToDevice, states[d].stream);
    }

    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      cudaStreamSynchronize(states[d].stream);
    }

    dim3 threads(256);
    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      for (const auto& shard : shards_by_dev[d]) {
        int count = shard.end - shard.begin;
        dim3 grids((count + 255) / 256);
        accelerate_particles_shard<<<grids, threads, 0, states[d].stream>>>(
            states[d].p, n, shard.begin, count, kSofteningSquared, kG);
      }
    }

    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      cudaStreamSynchronize(states[d].stream);
    }

    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      for (const auto& shard : shards_by_dev[d]) {
        int count = shard.end - shard.begin;
        dim3 grids((count + 255) / 256);
        update_particles_shard<<<grids, threads, 0, states[d].stream>>>(
            states[d].p, n, shard.begin, count, dt);
      }
    }

    for (int d = 0; d < devs; ++d) {
      cudaSetDevice(d);
      cudaStreamSynchronize(states[d].stream);
      for (const auto& shard : shards_by_dev[d]) {
        cudaMemcpy(particles_.data() + shard.begin, states[d].p + shard.begin,
                   sizeof(Particle) * (shard.end - shard.begin), cudaMemcpyDeviceToHost);
      }
    }

    double elapsed_seconds = ts0.Elapsed();
    kenergy_ = kinetic_energy(particles_);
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
  }  // end of the time step loop
  total_time_ = t0.Elapsed();
  total_flops_ = gflops * get_nsteps();
  av /= (double)(nf - 2);
  dev = sqrt(dev / (double)(nf - 2) - av * av);

  std::cout << "\n";
  std::cout << "# Total Energy        : " << kenergy_ << "\n";
  std::cout << "# Total Time (s)      : " << total_time_ << "\n";
  std::cout << "# Average Performance : " << av << " +- " << dev << "\n";
  std::cout << "==============================="
            << "\n";

  for (int d = 0; d < devs; ++d) {
    cudaSetDevice(d);
    cudaFree(states[d].p);
    cudaStreamDestroy(states[d].stream);
  }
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
