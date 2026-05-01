#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

using RealType = float;

struct Particle {
  RealType pos[3];
  RealType vel[3];
  RealType acc[3];
  RealType mass;
};

static RealType kinetic_energy(const std::vector<Particle>& particles) {
  RealType total = 0.0f;
  for (const auto& p : particles) {
    total += p.mass * (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]);
  }
  return 0.5f * total;
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 4096;
  if (n <= 0) throw std::runtime_error("n must be positive");

  std::vector<Particle> h_in(n);
  std::vector<Particle> h_out(n);

  std::mt19937 gen(42);
  std::uniform_real_distribution<RealType> pos_dist(0.0f, 1.0f);
  std::uniform_real_distribution<RealType> vel_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<RealType> mass_dist(0.0f, 1.0f);

  for (int i = 0; i < n; ++i) {
    h_in[i].pos[0] = pos_dist(gen);
    h_in[i].pos[1] = pos_dist(gen);
    h_in[i].pos[2] = pos_dist(gen);
  }
  gen.seed(42);
  for (int i = 0; i < n; ++i) {
    h_in[i].vel[0] = vel_dist(gen) * 1.0e-3f;
    h_in[i].vel[1] = vel_dist(gen) * 1.0e-3f;
    h_in[i].vel[2] = vel_dist(gen) * 1.0e-3f;
  }
  for (int i = 0; i < n; ++i) {
    h_in[i].acc[0] = 0.0f;
    h_in[i].acc[1] = 0.0f;
    h_in[i].acc[2] = 0.0f;
  }
  gen.seed(42);
  for (int i = 0; i < n; ++i) {
    h_in[i].mass = static_cast<RealType>(n) * mass_dist(gen);
  }

  const RealType dt = 0.1f;
  constexpr RealType kSofteningSquared = 1e-3f;
  constexpr RealType kG = 6.67259e-11f;

  sycl::queue q;
  Particle* in = sycl::malloc_device<Particle>(n, q);
  Particle* out = sycl::malloc_device<Particle>(n, q);
  if (!in || !out) throw std::runtime_error("malloc_device failed");
  q.memcpy(in, h_in.data(), sizeof(Particle) * n).wait();
  q.memset(out, 0, sizeof(Particle) * n).wait();

  sycl::range<1> local(256);
  sycl::range<1> global(((n + 255) / 256) * 256);
  q.submit([&](sycl::handler& h) {
    h.parallel_for<class nbody_like_two_usm_ptrs>(
        sycl::nd_range<1>(global, local), [=](sycl::nd_item<1> item) {
          const int i = static_cast<int>(item.get_global_id(0));
          if (i >= n) return;

          auto pi = in[i];
          RealType acc0 = pi.acc[0];
          RealType acc1 = pi.acc[1];
          RealType acc2 = pi.acc[2];
          for (int j = 0; j < n; ++j) {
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
          pi.acc[0] = 0.0f;
          pi.acc[1] = 0.0f;
          pi.acc[2] = 0.0f;
          out[i] = pi;
        });
  });
  q.wait();
  if (const char* sleep_ms = std::getenv("PROBE_SLEEP_MS")) {
    std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(sleep_ms)));
  }

  q.memcpy(h_out.data(), out, sizeof(Particle) * n).wait();

  int zero_rows = 0;
  for (const auto& p : h_out) {
    if (p.pos[0] == 0.0f && p.pos[1] == 0.0f && p.pos[2] == 0.0f &&
        p.mass == 0.0f) {
      ++zero_rows;
    }
  }

  std::cout << "n=" << n << " zero_rows=" << zero_rows
            << " energy=" << kinetic_energy(h_out)
            << " first_pos0=" << h_out.front().pos[0]
            << " first_mass=" << h_out.front().mass << "\n";

  sycl::free(in, q);
  sycl::free(out, q);
  return zero_rows == 0 && kinetic_energy(h_out) > 0.0f ? 0 : 2;
}
