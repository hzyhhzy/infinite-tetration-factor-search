#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fast2power {

using u64 = std::uint64_t;

inline constexpr u64 kWheel = 9'699'690;
inline constexpr std::array<std::uint32_t, 12> kProjectionPrimes = {
    5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43
};
inline constexpr int kMaxPrimePowers = 24;
inline constexpr int kMaxThreePowers = 40;
inline constexpr int kMaxTailProjectionPrimes = 2048;

struct ProjectionTable {
    std::array<u64, kMaxThreePowers> three_tower_mod{};
    int three_count = 0;
    std::array<std::array<u64, kMaxPrimePowers>, kProjectionPrimes.size()> tower_mod{};
    std::array<int, kProjectionPrimes.size()> counts{};
    std::vector<std::uint32_t> tail_primes;
    std::vector<std::array<u64, kMaxPrimePowers>> tail_tower_mod;
    int tail_count = 0;
};

struct GpuSurvivor {
    u64 p = 0;
    u64 cofactor = 0;
};

struct GpuBatchResult {
    std::vector<GpuSurvivor> survivors;
    u64 base_projection_passes = 0;
    u64 full_projection_passes = 0;
    u64 selected_passes = 0;
    bool output_overflow = false;
    double milliseconds = 0.0;
};

enum class GpuRoughFallbackReason : std::uint8_t {
    invalid_input,
    cached_projection_pass,
    base_two_probable_prime,
    rho_failure,
    factored_projection_pass
};

struct GpuRoughFallback {
    GpuSurvivor candidate;
    u64 factor_hint = 0;
    GpuRoughFallbackReason reason =
        GpuRoughFallbackReason::invalid_input;
};

struct GpuRoughFilterStats {
    u64 input_count = 0;
    u64 rejected_cached = 0;
    u64 rejected_factored = 0;
    u64 fallback_invalid = 0;
    u64 fallback_cached_pass = 0;
    u64 fallback_base_two_pass = 0;
    u64 fallback_rho_failure = 0;
    u64 fallback_factored_pass = 0;
    double milliseconds = 0.0;
    double wall_milliseconds = 0.0;
};

struct GpuRoughFilterResult {
    std::vector<GpuRoughFallback> fallbacks;
    GpuRoughFilterStats stats;
};

struct GpuScanner;
struct GpuScannerDeleter {
    void operator()(GpuScanner* scanner) const;
};
using GpuScannerPtr = std::unique_ptr<GpuScanner, GpuScannerDeleter>;

struct GpuRoughFilter;
struct GpuRoughFilterDeleter {
    void operator()(GpuRoughFilter* filter) const;
};
using GpuRoughFilterPtr =
    std::unique_ptr<GpuRoughFilter, GpuRoughFilterDeleter>;

std::vector<std::uint32_t> make_wheel_residues();
u64 count_wheel_candidates(u64 start, u64 end, const std::vector<std::uint32_t>& residues);

u64 pow_mod(u64 base, u64 exponent, u64 modulus);
bool is_prime(u64 n);
void initialize_tower_cache(std::uint32_t limit);
const std::uint32_t* tower_cache_data();
std::size_t tower_cache_size();
u64 tower_mod(u64 modulus);
// Optional verified divisor of the odd part of modulus.  Invalid hints fall
// back to the ordinary exact path.
u64 tower_mod_hint(u64 modulus, u64 factor_hint);
bool matches_tower_congruence(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor = 0
);
bool is_exact_factor(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor = 0
);
bool is_exact_factor_incremental(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor = 0
);
bool is_exact_factor_incremental_hint(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor,
    u64 factor_hint,
    bool cofactor_passed_base_two = false
);
bool matches_tower_congruence_incremental(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor = 0
);
bool matches_tower_congruence_incremental_hint(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor,
    u64 factor_hint,
    bool cofactor_passed_base_two = false
);
enum class EasyCheckResult {
    rejected,
    skipped,
    factor
};
EasyCheckResult check_easy_factor(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    std::uint32_t trial_bound,
    u64 unfactored_cofactor = 0
);
ProjectionTable make_projection_table(u64 end, std::uint32_t tail_prime_limit);
bool cpu_projection_test(u64 p, int projection_count, std::uint32_t tail_prime_limit);
bool cpu_three_primary_projection_test(u64 p);

GpuScannerPtr make_gpu_scanner(
    const std::vector<std::uint32_t>& residues,
    const ProjectionTable& table,
    std::size_t output_capacity
);

GpuBatchResult scan_gpu_batch(
    GpuScanner& scanner,
    u64 cycle_begin,
    std::uint32_t cycle_count,
    u64 start,
    u64 end,
    int projection_count,
    u64 easy_cofactor_max = 0,
    int finite_tower_height = 0,
    int max_v2 = 0
);

std::string gpu_description();

// The current host tower cache is uploaded once when this context is made.
// Call initialize_tower_cache() first.  The filter is lossless: only failure
// of an exact necessary divisor projection rejects an input; every uncertain
// case is returned in fallbacks.
GpuRoughFilterPtr make_gpu_rough_filter(
    std::uint32_t maximum_rho_iterations = 32'768
);
GpuRoughFilterResult filter_gpu_rough(
    GpuRoughFilter& filter,
    const std::vector<GpuSurvivor>& candidates
);

} // namespace fast2power
