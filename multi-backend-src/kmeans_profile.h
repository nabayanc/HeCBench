#ifndef KMEANS_PROFILE_H
#define KMEANS_PROFILE_H

#include <chrono>
#include <cstdlib>
#include <iostream>

struct KMeansProfile {
  double initial_feature_copy_s = 0.0;
  double feature_transpose_s = 0.0;
  double cluster_copy_s = 0.0;
  double membership_kernel_s = 0.0;
  double membership_copy_s = 0.0;
  double host_update_s = 0.0;
  double rmse_s = 0.0;
  long feature_transpose_launches = 0;
  long membership_kernel_launches = 0;
  long cluster_copies = 0;
  long membership_copies = 0;
};

inline bool kmeans_profile_enabled() {
  const char *value = std::getenv("KMEANS_PROFILE");
  return value && value[0] != '\0' && value[0] != '0';
}

inline bool kmeans_validation_enabled() {
  const char *value = std::getenv("KMEANS_VALIDATE");
  return kmeans_profile_enabled() || (value && value[0] != '\0' && value[0] != '0');
}

inline double kmeans_elapsed_s(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

inline void kmeans_print_profile(const KMeansProfile *profile) {
  if (!profile || !kmeans_profile_enabled()) return;
  std::cout << "Kmeans phase profile begin\n";
  std::cout << "Kmeans phase initial_feature_copy_s: " << profile->initial_feature_copy_s << "\n";
  std::cout << "Kmeans phase feature_transpose_s: " << profile->feature_transpose_s << "\n";
  std::cout << "Kmeans phase cluster_copy_s: " << profile->cluster_copy_s << "\n";
  std::cout << "Kmeans phase membership_kernel_s: " << profile->membership_kernel_s << "\n";
  std::cout << "Kmeans phase membership_copy_s: " << profile->membership_copy_s << "\n";
  std::cout << "Kmeans phase host_update_s: " << profile->host_update_s << "\n";
  std::cout << "Kmeans phase rmse_s: " << profile->rmse_s << "\n";
  std::cout << "Kmeans count feature_transpose_launches: " << profile->feature_transpose_launches << "\n";
  std::cout << "Kmeans count membership_kernel_launches: " << profile->membership_kernel_launches << "\n";
  std::cout << "Kmeans count cluster_copies: " << profile->cluster_copies << "\n";
  std::cout << "Kmeans count membership_copies: " << profile->membership_copies << "\n";
  std::cout << "Kmeans phase profile end\n";
}

#endif
