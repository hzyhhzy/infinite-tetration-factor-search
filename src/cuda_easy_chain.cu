#include "fast2power_easy_chain.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fast2power {
namespace {

constexpr int kTrialPrimeCapacity = 1'300;
// Observed chains in the full 62-bit range sample top out at depth 7.  A
// deeper chain is still safe: it is simply returned to the CPU fallback.
constexpr int kMaximumChainDepth = 8;
constexpr int kMaximumRhoCalls = 2;
// The product of the first 15 odd primes exceeds 2^62, so 14 slots are
// enough for every possible distinct-prime factorization in scope.
constexpr int kMaximumPrimeFactors = 14;
// Two total rho splits can leave at most three pending factors.
constexpr int kMaximumFactorStack = 3;

__constant__ std::uint32_t
    c_easy_chain_trial_primes[kTrialPrimeCapacity];

const std::uint16_t kFj64Bases[] = {
#include "fast2power/internal/fj64.inc"
};

static_assert(
    sizeof(kFj64Bases) / sizeof(kFj64Bases[0]) == 262'144
);

enum DeviceStatus : std::uint8_t {
    kCertifiedReject = 0,
    kCertifiedPass = 1,
    kNotPrime = 2,
    kFactorFailure = 3,
    kCapacityFailure = 4,
    kInvalidInput = 5
};

struct DeviceResult {
    std::uint8_t status = kCapacityFailure;
    std::uint8_t rho_calls = 0;
};

struct PollardAttempt {
    u64 factor = 0;
    std::uint32_t iterations = 0;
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
        // This exact remainder is important once the Carmichael chain reaches
        // moduli much smaller than the parent search interval.
        one = (u64(0) - modulus) % modulus;
    }

    __device__ __forceinline__ u64 add(
        u64 left,
        u64 right
    ) const {
        const u64 sum = left + right;
        return (sum >= modulus || sum < left)
            ? sum - modulus
            : sum;
    }

    __device__ __forceinline__ u64 sub(
        u64 left,
        u64 right
    ) const {
        u64 result = left - right;
        if (result > left) {
            result += modulus;
        }
        return result;
    }

    __device__ __forceinline__ u64 multiply(
        u64 left,
        u64 right
    ) const {
        const u64 low = left * right;
        const u64 high = __umul64hi(left, right);
        const u64 quotient = low * inverse;
        const u64 multiple_high =
            __umul64hi(quotient, modulus);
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

    __device__ __forceinline__ u64 to_standard(
        u64 value
    ) const {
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
    value =
        (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value =
        (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

__device__ __forceinline__ u64 binary_gcd(
    u64 left,
    u64 right
) {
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
        right >>=
            __ffsll(static_cast<long long>(right)) - 1;
        if (left > right) {
            const u64 temporary = left;
            left = right;
            right = temporary;
        }
        right -= left;
    } while (right != 0);
    return left << common_twos;
}

__device__ __forceinline__ bool strong_probable_prime(
    u64 value,
    std::uint32_t raw_base
) {
    const u64 standard_base = raw_base % value;
    if (standard_base == 0) {
        return true;
    }
    u64 odd = value - 1;
    const int twos =
        __ffsll(static_cast<long long>(odd)) - 1;
    odd >>= twos;
    const DeviceMontgomery montgomery(value);
    const u64 base = montgomery.from_small(
        static_cast<std::uint32_t>(standard_base)
    );
    u64 residue = montgomery.power(base, odd);
    const u64 minus_one =
        montgomery.sub(0, montgomery.one);
    if (
        residue == montgomery.one ||
        residue == minus_one
    ) {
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

// Return -1 for a composite, +1 for one of the small primes, and 0 when
// Miller-Rabin is still required.
__device__ __forceinline__ int classify_small_prime(
    u64 value
) {
    if (value < 2) {
        return -1;
    }
#define FAST2POWER_EASY_SMALL_PRIME(prime) \
    if (value % prime == 0) return value == prime ? 1 : -1
    FAST2POWER_EASY_SMALL_PRIME(2);
    FAST2POWER_EASY_SMALL_PRIME(3);
    FAST2POWER_EASY_SMALL_PRIME(5);
    FAST2POWER_EASY_SMALL_PRIME(7);
    FAST2POWER_EASY_SMALL_PRIME(11);
    FAST2POWER_EASY_SMALL_PRIME(13);
    FAST2POWER_EASY_SMALL_PRIME(17);
    FAST2POWER_EASY_SMALL_PRIME(19);
    FAST2POWER_EASY_SMALL_PRIME(23);
    FAST2POWER_EASY_SMALL_PRIME(29);
    FAST2POWER_EASY_SMALL_PRIME(31);
    FAST2POWER_EASY_SMALL_PRIME(37);
#undef FAST2POWER_EASY_SMALL_PRIME
    return 0;
}

// Finish the deterministic primality bases after base 2 and the small-prime
// screen are already known to pass.
__device__ __forceinline__ bool
passes_remaining_prime_bases_after_base_two(
    u64 value,
    const std::uint16_t* fj_bases
) {
    if (value <= 0xffff'ffffull) {
        return
            strong_probable_prime(value, 3) &&
            strong_probable_prime(value, 5) &&
            strong_probable_prime(value, 7) &&
            strong_probable_prime(value, 11);
    }
    u64 hash = value;
    hash =
        ((hash >> 32) ^ hash) * 0x45d9f3b3335b369ull;
    hash =
        ((hash >> 32) ^ hash) * 0x3335b36945d9f3bull;
    hash = ((hash >> 32) ^ hash) & 262'143;
    return strong_probable_prime(value, fj_bases[hash]);
}

// Complete deterministic primality test when the caller has already proved
// that value passes the strong base-2 test.  For 32-bit inputs the remaining
// bases are 3,5,7,11.  Above 32 bits, only the hashed FJ base remains.
__device__ __forceinline__ bool is_prime_after_base_two(
    u64 value,
    const std::uint16_t* fj_bases
) {
    const int small_prime = classify_small_prime(value);
    if (small_prime != 0) {
        return small_prime > 0;
    }
    return passes_remaining_prime_bases_after_base_two(
        value, fj_bases
    );
}

__device__ __forceinline__ bool is_prime_device(
    u64 value,
    const std::uint16_t* fj_bases
) {
    const int small_prime = classify_small_prime(value);
    if (small_prime != 0) {
        return small_prime > 0;
    }
    if (!strong_probable_prime(value, 2)) {
        return false;
    }
    return passes_remaining_prime_bases_after_base_two(
        value, fj_bases
    );
}

__device__ PollardAttempt pollard_brent_once(
    u64 modulus,
    u64 raw_seed,
    std::uint32_t maximum_iterations
) {
    constexpr std::uint32_t batch_size = 64;
    const DeviceMontgomery montgomery(modulus);
    const u64 first_hash = mix64(raw_seed);
    const u64 second_hash = mix64(first_hash);
    const auto raw_c = static_cast<std::uint32_t>(
        1 + first_hash % 1'009
    );
    const auto raw_y = static_cast<std::uint32_t>(
        2 + second_hash % 4'093
    );
    const u64 increment = montgomery.from_small(raw_c);
    u64 y = montgomery.from_small(raw_y);
    u64 x = 0;
    u64 saved_y = 0;
    u64 divisor = 1;
    std::uint32_t radius = 1;
    std::uint32_t iterations = 0;

    while (
        divisor == 1 && iterations < maximum_iterations
    ) {
        x = y;
        for (
            std::uint32_t index = 0;
            index < radius &&
                iterations < maximum_iterations;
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
                divisor == 1 &&
                iterations < maximum_iterations;
            offset += batch_size
        ) {
            saved_y = y;
            u64 product = montgomery.one;
            const std::uint32_t limit =
                min(batch_size, radius - offset);
            for (
                std::uint32_t index = 0;
                index < limit &&
                    iterations < maximum_iterations;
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
            divisor = binary_gcd(
                montgomery.to_standard(product),
                modulus
            );
        }
        if (radius <= (maximum_iterations >> 2)) {
            radius <<= 1;
        } else {
            radius = maximum_iterations;
        }
    }

    if (
        divisor == modulus &&
        iterations < maximum_iterations
    ) {
        do {
            saved_y = montgomery.add(
                montgomery.multiply(saved_y, saved_y),
                increment
            );
            ++iterations;
            divisor = binary_gcd(
                montgomery.to_standard(
                    montgomery.sub(x, saved_y)
                ),
                modulus
            );
        } while (
            divisor == 1 &&
            iterations < maximum_iterations
        );
    }
    return {
        divisor > 1 && divisor < modulus ? divisor : 0,
        iterations
    };
}

__device__ __forceinline__ bool add_prime_factor(
    u64* factor_primes,
    std::uint8_t* factor_exponents,
    int& count,
    u64 prime
) {
    for (int index = 0; index < count; ++index) {
        if (factor_primes[index] == prime) {
            ++factor_exponents[index];
            return true;
        }
    }
    if (count >= kMaximumPrimeFactors) {
        return false;
    }
    factor_primes[count] = prime;
    factor_exponents[count] = 1;
    ++count;
    return true;
}

__device__ bool factor_odd_bounded(
    u64 odd,
    int trial_prime_count,
    int maximum_rho_calls,
    std::uint32_t maximum_rho_iterations,
    u64 seed,
    const std::uint16_t* fj_bases,
    DeviceResult& result,
    u64* factor_primes,
    std::uint8_t* factor_exponents,
    int& factor_count
) {
    u64 remaining = odd;
    for (
        int index = 0;
        index < trial_prime_count;
        ++index
    ) {
        const u64 prime =
            c_easy_chain_trial_primes[index];
        if (prime * prime > remaining) {
            if (
                remaining != 1 &&
                !add_prime_factor(
                    factor_primes,
                    factor_exponents,
                    factor_count,
                    remaining
                )
            ) {
                result.status = kCapacityFailure;
                return false;
            }
            return true;
        }
        if (remaining % prime != 0) {
            continue;
        }
        do {
            if (!add_prime_factor(
                    factor_primes,
                    factor_exponents,
                    factor_count,
                    prime
                )) {
                result.status = kCapacityFailure;
                return false;
            }
            remaining /= prime;
        } while (
            remaining != 1 &&
            remaining % prime == 0
        );
        if (remaining == 1) {
            return true;
        }
    }
    if (remaining == 1) {
        return true;
    }

    u64 stack[kMaximumFactorStack]{};
    int stack_count = 1;
    stack[0] = remaining;
    while (stack_count != 0) {
        const u64 value = stack[--stack_count];
        if (is_prime_device(value, fj_bases)) {
            if (!add_prime_factor(
                    factor_primes,
                    factor_exponents,
                    factor_count,
                    value
                )) {
                result.status = kCapacityFailure;
                return false;
            }
            continue;
        }
        if (
            result.rho_calls >= maximum_rho_calls ||
            result.rho_calls >= kMaximumRhoCalls
        ) {
            result.status = kFactorFailure;
            return false;
        }
        const int call = result.rho_calls++;
        const PollardAttempt rho = pollard_brent_once(
            value,
            mix64(seed ^ value ^ u64(call)),
            maximum_rho_iterations
        );
        if (
            rho.factor <= 1 ||
            rho.factor >= value ||
            value % rho.factor != 0
        ) {
            result.status = kFactorFailure;
            return false;
        }
        if (stack_count > kMaximumFactorStack - 2) {
            result.status = kCapacityFailure;
            return false;
        }
        stack[stack_count++] = rho.factor;
        stack[stack_count++] = value / rho.factor;
    }
    return true;
}

__device__ __forceinline__ u64 lift_two_primary(
    u64 residue,
    u64 odd,
    int twos
) {
    for (int bit = 0; bit < twos; ++bit) {
        residue += odd * (residue & (u64(1) << bit));
    }
    return residue;
}

__device__ __forceinline__ u64 pow_two_standard(
    u64 exponent,
    u64 modulus
) {
    const DeviceMontgomery montgomery(modulus);
    const u64 two = montgomery.add(
        montgomery.one, montgomery.one
    );
    return montgomery.to_standard(
        montgomery.power(two, exponent)
    );
}

__device__ bool prime_tower_residue_bounded(
    u64 prime,
    int trial_prime_count,
    int maximum_rho_calls,
    std::uint32_t maximum_rho_iterations,
    const std::uint32_t* tower_cache,
    std::size_t tower_cache_entries,
    const std::uint16_t* fj_bases,
    DeviceResult& result,
    u64& tower_residue
) {
    // filter_gpu_easy_chain admits only rough-filter fallbacks tagged
    // base_two_probable_prime, so this root has already passed the exact same
    // strong base-2 test.  Recursive factor primality checks still use the
    // complete is_prime_device path above.
    if (!is_prime_after_base_two(prime, fj_bases)) {
        result.status = kNotPrime;
        return false;
    }
    if ((prime >> 1) < tower_cache_entries) {
        tower_residue = tower_cache[prime >> 1];
        return true;
    }

    u64 node_odd[kMaximumChainDepth]{};
    std::uint8_t node_twos[kMaximumChainDepth]{};
    int node_count = 1;
    node_odd[0] = prime;
    u64 current = prime - 1;
    u64 residue = 0;
    for (;;) {
        if (current <= 2) {
            residue = 0;
            break;
        }
        const int twos =
            __ffsll(static_cast<long long>(current)) - 1;
        const u64 odd = current >> twos;
        if (odd == 1) {
            residue = 0;
            break;
        }
        if ((odd >> 1) < tower_cache_entries) {
            residue = tower_cache[odd >> 1];
            residue = lift_two_primary(
                residue, odd, twos
            );
            break;
        }
        if (node_count >= kMaximumChainDepth) {
            result.status = kCapacityFailure;
            return false;
        }
        u64 factor_primes[kMaximumPrimeFactors]{};
        std::uint8_t
            factor_exponents[kMaximumPrimeFactors]{};
        int factor_count = 0;
        if (!factor_odd_bounded(
                odd,
                trial_prime_count,
                maximum_rho_calls,
                maximum_rho_iterations,
                mix64(prime ^ odd ^ u64(node_count)),
                fj_bases,
                result,
                factor_primes,
                factor_exponents,
                factor_count
            )) {
            return false;
        }
        u64 lambda = 1;
        for (int index = 0; index < factor_count; ++index) {
            u64 component = factor_primes[index] - 1;
            for (
                int copy = 1;
                copy < factor_exponents[index];
                ++copy
            ) {
                component *= factor_primes[index];
            }
            const u64 divisor =
                binary_gcd(lambda, component);
            lambda = (lambda / divisor) * component;
        }
        node_odd[node_count] = odd;
        node_twos[node_count] =
            static_cast<std::uint8_t>(twos);
        ++node_count;
        current = lambda;
    }

    for (int index = node_count - 1; index >= 0; --index) {
        residue = pow_two_standard(
            residue, node_odd[index]
        );
        residue = lift_two_primary(
            residue,
            node_odd[index],
            node_twos[index]
        );
    }
    tower_residue = residue;
    return true;
}

__device__ __forceinline__ bool projection_keep(
    u64 parent,
    u64 divisor,
    u64 tower_residue
) {
    const DeviceMontgomery montgomery(parent);
    const u64 two = montgomery.add(
        montgomery.one, montgomery.one
    );
    const u64 three = montgomery.add(
        two, montgomery.one
    );
    const u64 target = montgomery.sub(0, three);
    const u64 inverse_two =
        (montgomery.one & 1) == 0
        ? montgomery.one >> 1
        : (montgomery.one + parent) >> 1;
    const u64 inverse_power = montgomery.power(
        inverse_two, tower_residue
    );
    const u64 base = montgomery.multiply(
        target, inverse_power
    );
    return montgomery.power(
        base, (parent - 1) / divisor
    ) == montgomery.one;
}

__global__ void easy_chain_kernel(
    const GpuSurvivor* candidates,
    std::size_t count,
    int trial_prime_count,
    int maximum_rho_calls,
    std::uint32_t maximum_rho_iterations,
    const std::uint32_t* tower_cache,
    std::size_t tower_cache_entries,
    const std::uint16_t* fj_bases,
    DeviceResult* results
) {
    std::size_t index =
        std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        std::size_t(gridDim.x) * blockDim.x;
    for (; index < count; index += stride) {
        const GpuSurvivor candidate = candidates[index];
        DeviceResult result{};
        if (
            candidate.p <= 3 ||
            candidate.p >= (u64(1) << 62) ||
            (candidate.p & 1) == 0 ||
            candidate.cofactor <= 1 ||
            (candidate.cofactor & 1) == 0 ||
            (candidate.p - 1) % candidate.cofactor != 0
        ) {
            result.status = kInvalidInput;
            results[index] = result;
            continue;
        }
        u64 tower_residue = 0;
        if (prime_tower_residue_bounded(
                candidate.cofactor,
                trial_prime_count,
                maximum_rho_calls,
                maximum_rho_iterations,
                tower_cache,
                tower_cache_entries,
                fj_bases,
                result,
                tower_residue
            )) {
            result.status = projection_keep(
                candidate.p,
                candidate.cofactor,
                tower_residue
            ) ? kCertifiedPass : kCertifiedReject;
        }
        results[index] = result;
    }
}

std::vector<std::uint32_t> make_trial_primes() {
    constexpr std::uint32_t limit = 10'000;
    std::vector<bool> composite(limit + 1, false);
    std::vector<std::uint32_t> primes;
    for (std::uint32_t value = 2; value <= limit; ++value) {
        if (composite[value]) {
            continue;
        }
        primes.push_back(value);
        if (u64(value) * value <= limit) {
            for (
                std::uint32_t multiple = value * value;
                multiple <= limit;
                multiple += value
            ) {
                composite[multiple] = true;
            }
        }
    }
    return primes;
}

} // namespace

struct GpuEasyChain {
    GpuEasyChainOptions options;
    std::uint32_t* tower_cache = nullptr;
    std::uint16_t* fj_bases = nullptr;
    GpuSurvivor* candidates = nullptr;
    DeviceResult* results = nullptr;
    std::size_t tower_cache_entries = 0;
    std::size_t capacity = 0;
    int trial_prime_count = 0;
    int sm_count = 0;
    cudaEvent_t begin{};
    cudaEvent_t finish{};

    ~GpuEasyChain() {
        if (begin != nullptr) {
            cudaEventDestroy(begin);
        }
        if (finish != nullptr) {
            cudaEventDestroy(finish);
        }
        cudaFree(results);
        cudaFree(candidates);
        cudaFree(fj_bases);
        cudaFree(tower_cache);
    }

    void ensure_capacity(std::size_t required) {
        if (required <= capacity) {
            return;
        }
        cudaFree(results);
        cudaFree(candidates);
        results = nullptr;
        candidates = nullptr;
        cuda_check(cudaMalloc(
            &candidates,
            required * sizeof(GpuSurvivor)
        ), "cudaMalloc easy-chain candidates");
        cuda_check(cudaMalloc(
            &results,
            required * sizeof(DeviceResult)
        ), "cudaMalloc easy-chain results");
        capacity = required;
    }
};

void GpuEasyChainDeleter::operator()(
    GpuEasyChain* chain
) const {
    delete chain;
}

GpuEasyChainPtr make_gpu_easy_chain(
    GpuEasyChainOptions options
) {
    if (
        options.trial_bound < 3 ||
        options.trial_bound > 10'000
    ) {
        throw std::invalid_argument(
            "easy-chain trial_bound must be in 3..10000"
        );
    }
    if (
        options.maximum_rho_calls < 0 ||
        options.maximum_rho_calls > kMaximumRhoCalls
    ) {
        throw std::invalid_argument(
            "easy-chain maximum_rho_calls must be in 0..2"
        );
    }
    if (
        options.maximum_rho_calls != 0 &&
        (
            options.maximum_rho_iterations < 256 ||
            options.maximum_rho_iterations > (1u << 24)
        )
    ) {
        throw std::invalid_argument(
            "easy-chain maximum_rho_iterations must be in 256..16777216"
        );
    }
    const std::size_t entries = tower_cache_size();
    if (entries == 0 || tower_cache_data() == nullptr) {
        throw std::logic_error(
            "initialize_tower_cache must precede make_gpu_easy_chain"
        );
    }

    const auto primes = make_trial_primes();
    if (primes.size() > kTrialPrimeCapacity) {
        throw std::logic_error(
            "easy-chain trial-prime constant table is too small"
        );
    }

    GpuEasyChainPtr chain(new GpuEasyChain);
    chain->options = options;
    chain->tower_cache_entries = entries;
    chain->trial_prime_count = static_cast<int>(
        std::upper_bound(
            primes.begin(),
            primes.end(),
            options.trial_bound
        ) - primes.begin()
    );

    int device = 0;
    cudaDeviceProp properties{};
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    cuda_check(
        cudaGetDeviceProperties(&properties, device),
        "cudaGetDeviceProperties"
    );
    chain->sm_count = properties.multiProcessorCount;
    cuda_check(cudaMemcpyToSymbol(
        c_easy_chain_trial_primes,
        primes.data(),
        primes.size() * sizeof(std::uint32_t)
    ), "upload easy-chain trial primes");
    cuda_check(cudaMalloc(
        &chain->tower_cache,
        entries * sizeof(std::uint32_t)
    ), "cudaMalloc easy-chain tower cache");
    cuda_check(cudaMalloc(
        &chain->fj_bases,
        sizeof(kFj64Bases)
    ), "cudaMalloc easy-chain FJ bases");
    cuda_check(cudaMemcpy(
        chain->tower_cache,
        tower_cache_data(),
        entries * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice
    ), "upload easy-chain tower cache");
    cuda_check(cudaMemcpy(
        chain->fj_bases,
        kFj64Bases,
        sizeof(kFj64Bases),
        cudaMemcpyHostToDevice
    ), "upload easy-chain FJ bases");
    cuda_check(
        cudaEventCreate(&chain->begin),
        "cudaEventCreate easy-chain begin"
    );
    cuda_check(
        cudaEventCreate(&chain->finish),
        "cudaEventCreate easy-chain finish"
    );
    return chain;
}

GpuEasyChainResult filter_gpu_easy_chain(
    GpuEasyChain& chain,
    const std::vector<GpuRoughFallback>& fallbacks
) {
    GpuEasyChainResult result;
    result.stats.input_count = fallbacks.size();
    const auto wall_begin = std::chrono::steady_clock::now();

    std::vector<std::size_t> eligible_indices;
    std::vector<GpuSurvivor> candidates;
    eligible_indices.reserve(fallbacks.size());
    candidates.reserve(fallbacks.size());
    for (std::size_t index = 0;
         index < fallbacks.size();
         ++index) {
        if (
            fallbacks[index].reason !=
            GpuRoughFallbackReason::base_two_probable_prime
        ) {
            continue;
        }
        eligible_indices.push_back(index);
        candidates.push_back(fallbacks[index].candidate);
    }
    result.stats.eligible_count = candidates.size();
    result.stats.fallback_passthrough =
        fallbacks.size() - candidates.size();
    if (candidates.empty()) {
        result.fallbacks = fallbacks;
        result.stats.wall_milliseconds =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wall_begin
            ).count();
        return result;
    }

    chain.ensure_capacity(candidates.size());
    cuda_check(cudaMemcpy(
        chain.candidates,
        candidates.data(),
        candidates.size() * sizeof(GpuSurvivor),
        cudaMemcpyHostToDevice
    ), "upload easy-chain candidates");
    constexpr int threads = 64;
    const std::size_t required_blocks =
        candidates.size() / threads +
        (candidates.size() % threads != 0);
    const int blocks = static_cast<int>(
        std::min<std::size_t>(
            required_blocks,
            static_cast<std::size_t>(chain.sm_count) * 32
        )
    );
    cuda_check(
        cudaEventRecord(chain.begin),
        "record easy-chain begin"
    );
    easy_chain_kernel<<<blocks, threads>>>(
        chain.candidates,
        candidates.size(),
        chain.trial_prime_count,
        chain.options.maximum_rho_calls,
        chain.options.maximum_rho_iterations,
        chain.tower_cache,
        chain.tower_cache_entries,
        chain.fj_bases,
        chain.results
    );
    cuda_check(
        cudaGetLastError(),
        "launch easy-chain kernel"
    );
    cuda_check(
        cudaEventRecord(chain.finish),
        "record easy-chain finish"
    );
    cuda_check(
        cudaEventSynchronize(chain.finish),
        "synchronize easy-chain kernel"
    );
    float milliseconds = 0;
    cuda_check(cudaEventElapsedTime(
        &milliseconds, chain.begin, chain.finish
    ), "easy-chain elapsed time");
    result.stats.milliseconds = milliseconds;

    std::vector<DeviceResult> device_results(
        candidates.size()
    );
    cuda_check(cudaMemcpy(
        device_results.data(),
        chain.results,
        device_results.size() * sizeof(DeviceResult),
        cudaMemcpyDeviceToHost
    ), "copy easy-chain results");

    std::vector<std::uint8_t> rejected(
        fallbacks.size(), 0
    );
    for (std::size_t index = 0;
         index < device_results.size();
         ++index) {
        const DeviceResult device = device_results[index];
        result.stats.rho_calls += device.rho_calls;
        switch (device.status) {
        case kCertifiedReject:
            ++result.stats.rejected;
            rejected[eligible_indices[index]] = 1;
            break;
        case kCertifiedPass:
            ++result.stats.certified_pass;
            break;
        case kNotPrime:
            ++result.stats.fallback_not_prime;
            break;
        case kFactorFailure:
            ++result.stats.fallback_factor_failure;
            break;
        case kInvalidInput:
            ++result.stats.fallback_invalid;
            break;
        case kCapacityFailure:
        default:
            ++result.stats.fallback_capacity;
            break;
        }
    }

    result.fallbacks.reserve(
        fallbacks.size() - result.stats.rejected
    );
    for (std::size_t index = 0;
         index < fallbacks.size();
         ++index) {
        if (rejected[index] == 0) {
            result.fallbacks.push_back(fallbacks[index]);
        }
    }
    const u64 eligible_accounting =
        result.stats.rejected +
        result.stats.certified_pass +
        result.stats.fallback_not_prime +
        result.stats.fallback_factor_failure +
        result.stats.fallback_capacity +
        result.stats.fallback_invalid;
    if (
        eligible_accounting != result.stats.eligible_count ||
        result.fallbacks.size() + result.stats.rejected !=
            result.stats.input_count
    ) {
        throw std::logic_error(
            "easy-chain result count conservation failed"
        );
    }
    result.stats.wall_milliseconds =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wall_begin
        ).count();
    return result;
}

} // namespace fast2power
