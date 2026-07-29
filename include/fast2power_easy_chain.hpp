#pragma once

#include "fast2power.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace fast2power {

// A bounded, lossless GPU completion pass for rough-filter fallbacks whose
// cofactor passed the base-2 probable-prime route.  Only a deterministic
// primality proof, a complete bounded Carmichael chain, and an exact failed
// divisor projection can reject an input.  Every other outcome is returned
// unchanged in fallbacks.
struct GpuEasyChainOptions {
    std::uint32_t trial_bound = 2'000;
    int maximum_rho_calls = 2;
    std::uint32_t maximum_rho_iterations = 8'192;
};

struct GpuEasyChainStats {
    u64 input_count = 0;
    u64 eligible_count = 0;
    u64 rejected = 0;
    u64 certified_pass = 0;
    u64 fallback_passthrough = 0;
    u64 fallback_invalid = 0;
    u64 fallback_not_prime = 0;
    u64 fallback_factor_failure = 0;
    u64 fallback_capacity = 0;
    u64 rho_calls = 0;
    double milliseconds = 0.0;
    double wall_milliseconds = 0.0;
};

struct GpuEasyChainResult {
    std::vector<GpuRoughFallback> fallbacks;
    GpuEasyChainStats stats;
};

struct GpuEasyChain;
struct GpuEasyChainDeleter {
    void operator()(GpuEasyChain* chain) const;
};
using GpuEasyChainPtr =
    std::unique_ptr<GpuEasyChain, GpuEasyChainDeleter>;

// The current host tower cache is copied to the GPU by this constructor.
// initialize_tower_cache() must therefore be called first.
GpuEasyChainPtr make_gpu_easy_chain(
    GpuEasyChainOptions options = {}
);

GpuEasyChainResult filter_gpu_easy_chain(
    GpuEasyChain& chain,
    const std::vector<GpuRoughFallback>& fallbacks
);

} // namespace fast2power
