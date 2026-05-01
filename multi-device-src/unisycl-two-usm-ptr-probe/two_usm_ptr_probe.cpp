#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

struct Particle {
  float pos[3];
  float vel[3];
  float acc[3];
  float mass;
};

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 4096;
  if (n <= 0) throw std::runtime_error("n must be positive");

  std::vector<Particle> h_in(n);
  std::vector<Particle> h_out(n);
  for (int i = 0; i < n; ++i) {
    h_in[i].pos[0] = 1.0f + i;
    h_in[i].pos[1] = 2.0f + i;
    h_in[i].pos[2] = 3.0f + i;
    h_in[i].vel[0] = 0.1f * i;
    h_in[i].vel[1] = 0.2f * i;
    h_in[i].vel[2] = 0.3f * i;
    h_in[i].acc[0] = 4.0f;
    h_in[i].acc[1] = 5.0f;
    h_in[i].acc[2] = 6.0f;
    h_in[i].mass = 7.0f + i;
  }

  sycl::queue q;
  Particle* in = sycl::malloc_device<Particle>(n, q);
  Particle* out = sycl::malloc_device<Particle>(n, q);
  if (!in || !out) throw std::runtime_error("malloc_device failed");

  q.memcpy(in, h_in.data(), sizeof(Particle) * n).wait();
  q.memset(out, 0, sizeof(Particle) * n).wait();

  sycl::range<1> local(256);
  sycl::range<1> global(((n + 255) / 256) * 256);
  q.submit([&](sycl::handler& h) {
    h.parallel_for<class two_usm_particle_ptrs>(
        sycl::nd_range<1>(global, local), [=](sycl::nd_item<1> item) {
          const int i = static_cast<int>(item.get_global_id(0));
          if (i >= n) return;
          Particle p = in[i];
          p.pos[0] += 10.0f;
          p.pos[1] += 20.0f;
          p.pos[2] += 30.0f;
          p.vel[0] += p.acc[0];
          p.vel[1] += p.acc[1];
          p.vel[2] += p.acc[2];
          p.acc[0] = 0.0f;
          p.acc[1] = 0.0f;
          p.acc[2] = 0.0f;
          p.mass += 1.0f;
          out[i] = p;
        });
  });
  q.wait();

  q.memcpy(h_out.data(), out, sizeof(Particle) * n).wait();

  int bad = 0;
  double checksum = 0.0;
  for (int i = 0; i < n; ++i) {
    const bool ok = std::fabs(h_out[i].pos[0] - (h_in[i].pos[0] + 10.0f)) < 1e-5f &&
                    std::fabs(h_out[i].pos[1] - (h_in[i].pos[1] + 20.0f)) < 1e-5f &&
                    std::fabs(h_out[i].pos[2] - (h_in[i].pos[2] + 30.0f)) < 1e-5f &&
                    std::fabs(h_out[i].vel[0] - (h_in[i].vel[0] + h_in[i].acc[0])) < 1e-5f &&
                    std::fabs(h_out[i].vel[1] - (h_in[i].vel[1] + h_in[i].acc[1])) < 1e-5f &&
                    std::fabs(h_out[i].vel[2] - (h_in[i].vel[2] + h_in[i].acc[2])) < 1e-5f &&
                    h_out[i].acc[0] == 0.0f && h_out[i].acc[1] == 0.0f &&
                    h_out[i].acc[2] == 0.0f &&
                    std::fabs(h_out[i].mass - (h_in[i].mass + 1.0f)) < 1e-5f;
    if (!ok && bad < 8) {
      std::cerr << "bad[" << i << "] pos0=" << h_out[i].pos[0]
                << " expected=" << (h_in[i].pos[0] + 10.0f)
                << " mass=" << h_out[i].mass
                << " expected_mass=" << (h_in[i].mass + 1.0f) << "\n";
    }
    bad += ok ? 0 : 1;
    checksum += h_out[i].pos[0] + h_out[i].pos[1] + h_out[i].pos[2] +
                h_out[i].vel[0] + h_out[i].vel[1] + h_out[i].vel[2] +
                h_out[i].acc[0] + h_out[i].acc[1] + h_out[i].acc[2] +
                h_out[i].mass;
  }

  sycl::free(in, q);
  sycl::free(out, q);

  std::cout << "n=" << n << " bad=" << bad << " checksum=" << checksum << "\n";
  return bad == 0 ? 0 : 2;
}
