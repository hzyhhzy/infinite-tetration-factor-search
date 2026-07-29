#include "fast2power.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fast2power {
namespace {

enum DeviceStatus : std::uint8_t {
    kInvalidInput = 0,
    kRejectedCached = 1,
    kRejectedFactored = 2,
    kCachedPass = 3,
    kBaseTwoPass = 4,
    kRhoFailure = 5,
    kFactoredPass = 6
};

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::ostringstream message;
        message << operation << ": " << cudaGetErrorString(status);
        throw std::runtime_error(message.str());
    }
}

struct DeviceMontgomery {
    u64 modulus;
    u64 inverse;
    u64 one;

    __device__ explicit DeviceMontgomery(u64 value)
        : modulus(value), inverse(1), one(0) {
#pragma unroll
        for (int index = 0; index < 6; ++index) {
            inverse *= 2 - modulus * inverse;
        }
        one = (u64(0) - modulus) % modulus;
    }

    __device__ __forceinline__ u64 add(u64 left, u64 right) const {
        const u64 sum = left + right;
        return (sum >= modulus || sum < left) ? sum - modulus : sum;
    }

    __device__ __forceinline__ u64 sub(u64 left, u64 right) const {
        u64 difference = left - right;
        if (difference > left) {
            difference += modulus;
        }
        return difference;
    }

    __device__ __forceinline__ u64 multiply(
        u64 left,
        u64 right
    ) const {
        const u64 low = left * right;
        const u64 high = __umul64hi(left, right);
        const u64 quotient = low * inverse;
        const u64 multiple_high = __umul64hi(quotient, modulus);
        u64 result = high - multiple_high;
        if (result > high) {
            result += modulus;
        }
        return result;
    }

    __device__ __forceinline__ u64 from_small(
        std::uint32_t value
    ) const {
        u64 result = 0;
        u64 addend = one;
        while (value != 0) {
            if ((value & 1u) != 0) {
                result = add(result, addend);
            }
            value >>= 1;
            if (value != 0) {
                addend = add(addend, addend);
            }
        }
        return result;
    }

    __device__ __forceinline__ u64 to_standard(u64 value) const {
        return multiply(value, 1);
    }

    __device__ __forceinline__ u64 power(
        u64 base,
        u64 exponent
    ) const {
        u64 result = one;
        while (exponent != 0) {
            if ((exponent & 1) != 0) {
                result = multiply(result, base);
            }
            exponent >>= 1;
            if (exponent != 0) {
                base = multiply(base, base);
            }
        }
        return result;
    }
};

__device__ __forceinline__ u64 mix64(u64 value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

__device__ __forceinline__ u64 binary_gcd(u64 left, u64 right) {
    if (left == 0) {
        return right;
    }
    if (right == 0) {
        return left;
    }
    const int common_twos =
        __ffsll(static_cast<long long>(left | right)) - 1;
    left >>= __ffsll(static_cast<long long>(left)) - 1;
    do {
        right >>= __ffsll(static_cast<long long>(right)) - 1;
        if (left > right) {
            const u64 temporary = left;
            left = right;
            right = temporary;
        }
        right -= left;
    } while (right != 0);
    return left << common_twos;
}

struct PollardAttempt {
    u64 factor;
    std::uint32_t iterations;
};

__device__ PollardAttempt pollard_brent_once(
    u64 modulus,
    u64 raw_seed,
    std::uint32_t maximum_iterations
) {
    constexpr std::uint32_t batch_size = 64;
    const DeviceMontgomery montgomery(modulus);
    const u64 first_hash = mix64(raw_seed);
    const u64 second_hash = mix64(first_hash);
    const auto raw_c =
        static_cast<std::uint32_t>(1 + first_hash % 1'009);
    const auto raw_y =
        static_cast<std::uint32_t>(2 + second_hash % 4'093);
    const u64 increment = montgomery.from_small(raw_c);
    u64 y = montgomery.from_small(raw_y);
    u64 x = 0;
    u64 saved_y = 0;
    u64 gcd = 1;
    std::uint32_t radius = 1;
    std::uint32_t iterations = 0;

    while (gcd == 1 && iterations < maximum_iterations) {
        x = y;
        for (
            std::uint32_t index = 0;
            index < radius && iterations < maximum_iterations;
            ++index
        ) {
            y = montgomery.add(
                montgomery.multiply(y, y), increment
            );
            ++iterations;
        }
        if (iterations >= maximum_iterations) {
            break;
        }
        for (
            std::uint32_t offset = 0;
            offset < radius &&
                gcd == 1 &&
                iterations < maximum_iterations;
            offset += batch_size
        ) {
            saved_y = y;
            u64 product = montgomery.one;
            const std::uint32_t limit =
                min(batch_size, radius - offset);
            for (
                std::uint32_t index = 0;
                index < limit && iterations < maximum_iterations;
                ++index
            ) {
                y = montgomery.add(
                    montgomery.multiply(y, y), increment
                );
                product = montgomery.multiply(
                    product, montgomery.sub(x, y)
                );
                ++iterations;
            }
            gcd = binary_gcd(
                montgomery.to_standard(product), modulus
            );
        }
        if (radius <= (maximum_iterations >> 2)) {
            radius <<= 1;
        } else {
            radius = maximum_iterations;
        }
    }

    if (gcd == modulus) {
        do {
            saved_y = montgomery.add(
                montgomery.multiply(saved_y, saved_y), increment
            );
            ++iterations;
            gcd = binary_gcd(
                montgomery.to_standard(
                    montgomery.sub(x, saved_y)
                ),
                modulus
            );
        } while (
            gcd == 1 && iterations < maximum_iterations
        );
    }
    return {
        gcd > 1 && gcd < modulus ? gcd : 0,
        iterations
    };
}

__device__ __forceinline__ bool strong_base_two_probable_prime(
    u64 value
) {
    if (value < 2) {
        return false;
    }
    if ((value & 1) == 0) {
        return value == 2;
    }
    u64 odd_part = value - 1;
    const int twos =
        __ffsll(static_cast<long long>(odd_part)) - 1;
    odd_part >>= twos;
    const DeviceMontgomery montgomery(value);
    const u64 two = montgomery.add(
        montgomery.one, montgomery.one
    );
    u64 residue = montgomery.power(two, odd_part);
    const u64 minus_one = montgomery.sub(0, montgomery.one);
    if (residue == montgomery.one || residue == minus_one) {
        return true;
    }
    for (int index = 1; index < twos; ++index) {
        residue = montgomery.multiply(residue, residue);
        if (residue == minus_one) {
            return true;
        }
        if (residue == montgomery.one) {
            return false;
        }
    }
    return false;
}

__device__ __forceinline__ bool divisor_projection_keep(
    u64 parent,
    u64 divisor,
    u64 tower_residue
) {
    if (
        divisor <= 1 ||
        (parent - 1) % divisor != 0
    ) {
        return true;
    }
    const DeviceMontgomery montgomery(parent);
    const u64 two = montgomery.add(
        montgomery.one, montgomery.one
    );
    const u64 three = montgomery.add(two, montgomery.one);
    const u64 target = montgomery.sub(0, three);
    const u64 inverse_two = (montgomery.one & 1) == 0
        ? montgomery.one >> 1
        : (montgomery.one + parent) >> 1;
    const u64 inverse_power = montgomery.power(
        inverse_two, tower_residue
    );
    const u64 base = montgomery.multiply(target, inverse_power);
    return montgomery.power(
        base, (parent - 1) / divisor
    ) == montgomery.one;
}

__global__ void rough_filter_route_kernel(
    const GpuSurvivor* candidates,
    std::size_t count,
    const std::uint32_t* tower_cache,
    std::size_t tower_cache_entries,
    u64* work_indices,
    unsigned long long* work_count,
    u64* factor_hints,
    std::uint8_t* statuses
) {
    std::size_t index =
        std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        std::size_t(gridDim.x) * blockDim.x;
    for (; index < count; index += stride) {
        const GpuSurvivor candidate = candidates[index];
        const u64 parent = candidate.p;
        const u64 rough = candidate.cofactor;
        factor_hints[index] = 0;

        if (
            parent <= 3 ||
            parent >= (u64(1) << 62) ||
            (parent & 1) == 0 ||
            rough <= 1 ||
            (rough & 1) == 0 ||
            (parent - 1) % rough != 0
        ) {
            statuses[index] = kInvalidInput;
            continue;
        }

        if ((rough >> 1) < tower_cache_entries) {
            statuses[index] = divisor_projection_keep(
                parent, rough, tower_cache[rough >> 1]
            ) ? kCachedPass : kRejectedCached;
            continue;
        }

        // This probable-prime result only routes work.  Passing never rejects
        // an input, so base-2 pseudoprimes remain fully covered by the CPU.
        if (strong_base_two_probable_prime(rough)) {
            statuses[index] = kBaseTwoPass;
            continue;
        }

        statuses[index] = kRhoFailure;
        const u64 work_index = atomicAdd(work_count, 1ull);
        work_indices[work_index] = index;
    }
}

__global__ void rough_filter_work_kernel(
    const GpuSurvivor* candidates,
    const u64* work_indices,
    const unsigned long long* work_count,
    std::size_t tower_cache_entries,
    const std::uint32_t* tower_cache,
    std::uint32_t maximum_iterations,
    u64 seed_offset,
    u64* factor_hints,
    std::uint8_t* statuses
) {
    u64 work_index =
        u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const u64 count = *work_count;
    for (; work_index < count; work_index += stride) {
        const u64 index = work_indices[work_index];
        const GpuSurvivor candidate = candidates[index];
        const u64 parent = candidate.p;
        const u64 rough = candidate.cofactor;
        const PollardAttempt rho = pollard_brent_once(
            rough,
            mix64(rough ^ seed_offset),
            maximum_iterations
        );
        if (
            rho.factor <= 1 ||
            rho.factor >= rough ||
            rough % rho.factor != 0
        ) {
            statuses[index] = kRhoFailure;
            continue;
        }
        const u64 divisor =
            min(rho.factor, rough / rho.factor);
        factor_hints[index] = divisor;
        if ((divisor >> 1) >= tower_cache_entries) {
            statuses[index] = kFactoredPass;
            continue;
        }
        statuses[index] = divisor_projection_keep(
            parent, divisor, tower_cache[divisor >> 1]
        ) ? kFactoredPass : kRejectedFactored;
    }
}

} // namespace

struct GpuRoughFilter {
    std::uint32_t* tower_cache = nullptr;
    GpuSurvivor* candidates = nullptr;
    u64* work_indices = nullptr;
    unsigned long long* work_count = nullptr;
    u64* factor_hints = nullptr;
    std::uint8_t* statuses = nullptr;
    std::size_t tower_cache_entries = 0;
    std::size_t capacity = 0;
    std::uint32_t maximum_iterations = 32'768;
    u64 launch_index = 0;
    int sm_count = 0;
    cudaEvent_t begin{};
    cudaEvent_t finish{};

    ~GpuRoughFilter() {
        if (begin != nullptr) {
            cudaEventDestroy(begin);
        }
        if (finish != nullptr) {
            cudaEventDestroy(finish);
        }
        cudaFree(statuses);
        cudaFree(factor_hints);
        cudaFree(work_count);
        cudaFree(work_indices);
        cudaFree(candidates);
        cudaFree(tower_cache);
    }

    void ensure_capacity(std::size_t required) {
        if (required <= capacity) {
            return;
        }
        cudaFree(statuses);
        cudaFree(factor_hints);
        cudaFree(work_indices);
        cudaFree(candidates);
        candidates = nullptr;
        work_indices = nullptr;
        factor_hints = nullptr;
        statuses = nullptr;
        cuda_check(cudaMalloc(
            &candidates, required * sizeof(GpuSurvivor)
        ), "cudaMalloc rough candidates");
        cuda_check(cudaMalloc(
            &factor_hints, required * sizeof(u64)
        ), "cudaMalloc rough factor hints");
        cuda_check(cudaMalloc(
            &work_indices, required * sizeof(u64)
        ), "cudaMalloc rough work indices");
        cuda_check(cudaMalloc(
            &statuses, required * sizeof(std::uint8_t)
        ), "cudaMalloc rough statuses");
        capacity = required;
    }
};

void GpuRoughFilterDeleter::operator()(
    GpuRoughFilter* filter
) const {
    delete filter;
}

GpuRoughFilterPtr make_gpu_rough_filter(
    std::uint32_t maximum_rho_iterations
) {
    if (maximum_rho_iterations < 256) {
        throw std::invalid_argument(
            "maximum_rho_iterations must be at least 256"
        );
    }
    const std::size_t entries = tower_cache_size();
    if (entries == 0 || tower_cache_data() == nullptr) {
        throw std::logic_error(
            "initialize_tower_cache must precede make_gpu_rough_filter"
        );
    }
    GpuRoughFilterPtr filter(new GpuRoughFilter);
    filter->tower_cache_entries = entries;
    filter->maximum_iterations = maximum_rho_iterations;
    cudaDeviceProp properties{};
    int device = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cuda_check(
        cudaGetDeviceProperties(&properties, device),
        "cudaGetDeviceProperties"
    );
    filter->sm_count = properties.multiProcessorCount;
    cuda_check(cudaMalloc(
        &filter->tower_cache,
        entries * sizeof(std::uint32_t)
    ), "cudaMalloc rough tower cache");
    cuda_check(cudaMalloc(
        &filter->work_count,
        sizeof(unsigned long long)
    ), "cudaMalloc rough work count");
    cuda_check(cudaMemcpy(
        filter->tower_cache,
        tower_cache_data(),
        entries * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice
    ), "upload rough tower cache");
    cuda_check(
        cudaEventCreate(&filter->begin),
        "cudaEventCreate rough begin"
    );
    cuda_check(
        cudaEventCreate(&filter->finish),
        "cudaEventCreate rough finish"
    );
    return filter;
}

GpuRoughFilterResult filter_gpu_rough(
    GpuRoughFilter& filter,
    const std::vector<GpuSurvivor>& candidates
) {
    GpuRoughFilterResult result;
    result.stats.input_count = candidates.size();
    if (candidates.empty()) {
        return result;
    }
    const auto wall_begin = std::chrono::steady_clock::now();
    filter.ensure_capacity(candidates.size());
    cuda_check(cudaMemcpy(
        filter.candidates,
        candidates.data(),
        candidates.size() * sizeof(GpuSurvivor),
        cudaMemcpyHostToDevice
    ), "upload rough candidates");

    constexpr int route_threads = 128;
    const int route_blocks = std::min<int>(
        (
            static_cast<int>(candidates.size()) +
            route_threads - 1
        ) / route_threads,
        filter.sm_count * 32
    );
    cuda_check(
        cudaEventRecord(filter.begin),
        "record rough filter begin"
    );
    cuda_check(cudaMemset(
        filter.work_count, 0, sizeof(unsigned long long)
    ), "clear rough work count");
    rough_filter_route_kernel<<<route_blocks, route_threads>>>(
        filter.candidates,
        candidates.size(),
        filter.tower_cache,
        filter.tower_cache_entries,
        filter.work_indices,
        filter.work_count,
        filter.factor_hints,
        filter.statuses
    );
    cuda_check(cudaGetLastError(), "launch rough filter route");
    constexpr int work_threads = 64;
    const int work_blocks = std::min<int>(
        (
            static_cast<int>(candidates.size()) +
            work_threads - 1
        ) / work_threads,
        filter.sm_count * 32
    );
    rough_filter_work_kernel<<<work_blocks, work_threads>>>(
        filter.candidates,
        filter.work_indices,
        filter.work_count,
        filter.tower_cache_entries,
        filter.tower_cache,
        filter.maximum_iterations,
        (++filter.launch_index) * 0xa0761d6478bd642full,
        filter.factor_hints,
        filter.statuses
    );
    cuda_check(cudaGetLastError(), "launch rough filter work");
    cuda_check(
        cudaEventRecord(filter.finish),
        "record rough filter finish"
    );
    cuda_check(
        cudaEventSynchronize(filter.finish),
        "synchronize rough filter"
    );
    float milliseconds = 0;
    cuda_check(cudaEventElapsedTime(
        &milliseconds, filter.begin, filter.finish
    ), "rough filter elapsed time");
    result.stats.milliseconds = milliseconds;

    std::vector<u64> hints(candidates.size());
    std::vector<std::uint8_t> statuses(candidates.size());
    cuda_check(cudaMemcpy(
        hints.data(),
        filter.factor_hints,
        hints.size() * sizeof(u64),
        cudaMemcpyDeviceToHost
    ), "copy rough factor hints");
    cuda_check(cudaMemcpy(
        statuses.data(),
        filter.statuses,
        statuses.size() * sizeof(std::uint8_t),
        cudaMemcpyDeviceToHost
    ), "copy rough statuses");

    result.fallbacks.reserve(candidates.size());
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        GpuRoughFallbackReason reason{};
        bool fallback = true;
        switch (statuses[index]) {
        case kRejectedCached:
            ++result.stats.rejected_cached;
            fallback = false;
            break;
        case kRejectedFactored:
            ++result.stats.rejected_factored;
            fallback = false;
            break;
        case kCachedPass:
            ++result.stats.fallback_cached_pass;
            reason = GpuRoughFallbackReason::cached_projection_pass;
            break;
        case kBaseTwoPass:
            ++result.stats.fallback_base_two_pass;
            reason = GpuRoughFallbackReason::base_two_probable_prime;
            break;
        case kRhoFailure:
            ++result.stats.fallback_rho_failure;
            reason = GpuRoughFallbackReason::rho_failure;
            break;
        case kFactoredPass:
            ++result.stats.fallback_factored_pass;
            reason = GpuRoughFallbackReason::factored_projection_pass;
            break;
        default:
            ++result.stats.fallback_invalid;
            reason = GpuRoughFallbackReason::invalid_input;
            break;
        }
        if (fallback) {
            result.fallbacks.push_back({
                candidates[index],
                hints[index],
                reason
            });
        }
    }
    result.stats.wall_milliseconds =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wall_begin
        ).count();
    return result;
}

} // namespace fast2power
