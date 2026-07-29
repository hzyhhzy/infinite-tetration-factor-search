#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

#include "fast2power.hpp"
#include "fast2power_easy_chain.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using u64 = std::uint64_t;

constexpr u64 kMinimum = u64(1) << 40;
constexpr u64 kMaximumExclusive = std::numeric_limits<u64>::max() / 4;
constexpr std::uint32_t kFormWheel = 53'599; // 7 * 13 * 19 * 31
constexpr int kFormBlockSize = 128;
constexpr int kProjectionBlockSize = 256;
constexpr int kProjectionGridMultiplier = 16;
constexpr int kV2HistogramSize = 64;
constexpr int kComponentCount = 12;
constexpr int kComponentMaxPrimePowers = 32;
constexpr int kThreeMaxPrimePowers = 40;
constexpr std::uint32_t kDefaultQLimit = 43;
constexpr std::uint32_t kMaximumQLimit = 10'000;
constexpr int kTailBandWidth = 32;
constexpr int kModeBoth = 0;
constexpr int kModeLow = 9;   // Keep v2(p-1) < 10.
constexpr int kModeFull = 63; // p < 2^62, so every possible v2 is included.
constexpr int kBackendBoth = 0;
constexpr int kBackendNone = 1;
constexpr int kBackendNaive = 2;
constexpr int kBackendWork = 3;
constexpr int kBackendQueue = 4;
constexpr int kTailBackendQMajor = 1;
constexpr int kTailBackendBand = 2;
constexpr int kExactBackendDirect = 1;
constexpr int kExactBackendRough = 2;
constexpr int kExactBackendCompare = 3;

constexpr std::array<std::uint32_t, kComponentCount> kComponentPrimes = {
    5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43
};

__constant__ u64
    c_component_tower_mod[kComponentCount][kComponentMaxPrimePowers];

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

struct Options {
    u64 start = 9'000'000'000'000ull;
    u64 end = 9'001'000'000'000ull;
    u64 tile_rows = 262'144;
    u64 value_capacity = 32'000'000;
    int repeats = 3;
    int mode = kModeFull;
    int backend = kBackendBoth;
    int tail_backend = kTailBackendBand;
    int exact_backend = kExactBackendRough;
    std::uint32_t q_limit = kDefaultQLimit;
    std::uint32_t tower_cache = 10'000'000;
    u64 p_window = 0;
    u64 window_tiles = 2;
    u64 checkpoint_seconds = 0;
    u64 progress_seconds = 0;
    unsigned cpu_threads =
        std::min(
            24u,
            std::max(1u, std::thread::hardware_concurrency())
        );
    std::size_t cpu_chunk = 8;
    std::string checkpoint;
    bool exact = false;
    bool cpu_check = false;
    bool q_limit_explicit = false;
    bool backend_explicit = false;
    bool exact_backend_explicit = false;
    bool repeats_explicit = false;
    bool tile_rows_explicit = false;
    bool value_capacity_explicit = false;
    bool tower_cache_explicit = false;
    bool deduplicate_exact = false;
    bool stop_on_factor = false;
};

u64 parse_u64(const char* text) {
    std::size_t used = 0;
    const std::string value(text);
    const u64 result = std::stoull(value, &used, 0);
    if (used != value.size()) {
        throw std::invalid_argument("invalid integer: " + value);
    }
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        const auto value = [&]() -> const char* {
            if (++i >= argc) {
                throw std::invalid_argument("missing value after " + argument);
            }
            return argv[i];
        };
        if (argument == "--start") {
            options.start = parse_u64(value());
        } else if (argument == "--end") {
            options.end = parse_u64(value());
        } else if (argument == "--tile-rows") {
            options.tile_rows = parse_u64(value());
            options.tile_rows_explicit = true;
        } else if (argument == "--value-capacity") {
            options.value_capacity = parse_u64(value());
            options.value_capacity_explicit = true;
        } else if (argument == "--repeats") {
            options.repeats = static_cast<int>(parse_u64(value()));
            options.repeats_explicit = true;
        } else if (argument == "--q-limit") {
            const u64 limit = parse_u64(value());
            if (limit > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--q-limit is out of range");
            }
            options.q_limit = static_cast<std::uint32_t>(limit);
            options.q_limit_explicit = true;
        } else if (argument == "--tower-cache") {
            const u64 cache = parse_u64(value());
            if (cache > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--tower-cache is out of range");
            }
            options.tower_cache = static_cast<std::uint32_t>(cache);
            options.tower_cache_explicit = true;
        } else if (argument == "--cpu-threads") {
            const u64 threads = parse_u64(value());
            if (threads > std::numeric_limits<unsigned>::max()) {
                throw std::invalid_argument("--cpu-threads is out of range");
            }
            options.cpu_threads = static_cast<unsigned>(threads);
        } else if (argument == "--cpu-chunk") {
            const u64 chunk = parse_u64(value());
            if (chunk > std::numeric_limits<std::size_t>::max()) {
                throw std::invalid_argument("--cpu-chunk is out of range");
            }
            options.cpu_chunk = static_cast<std::size_t>(chunk);
        } else if (argument == "--checkpoint") {
            options.checkpoint = value();
        } else if (argument == "--p-window") {
            options.p_window = parse_u64(value());
        } else if (argument == "--window-tiles") {
            options.window_tiles = parse_u64(value());
        } else if (argument == "--checkpoint-seconds") {
            options.checkpoint_seconds = parse_u64(value());
        } else if (argument == "--progress-seconds") {
            options.progress_seconds = parse_u64(value());
        } else if (argument == "--deduplicate-exact") {
            options.deduplicate_exact = true;
        } else if (argument == "--stop-on-factor") {
            options.stop_on_factor = true;
        } else if (argument == "--exact") {
            options.exact = true;
        } else if (argument == "--exact-backend") {
            options.exact_backend_explicit = true;
            const std::string backend = value();
            if (backend == "direct") {
                options.exact_backend = kExactBackendDirect;
            } else if (backend == "rough") {
                options.exact_backend = kExactBackendRough;
            } else if (backend == "compare") {
                options.exact_backend = kExactBackendCompare;
            } else {
                throw std::invalid_argument(
                    "--exact-backend must be direct, rough, or compare"
                );
            }
        } else if (argument == "--tail-backend") {
            const std::string backend = value();
            if (backend == "q-major") {
                options.tail_backend = kTailBackendQMajor;
            } else if (backend == "band") {
                options.tail_backend = kTailBackendBand;
            } else {
                throw std::invalid_argument(
                    "--tail-backend must be q-major or band"
                );
            }
        } else if (argument == "--mode") {
            const std::string mode = value();
            if (mode == "both") {
                options.mode = 0;
            } else if (mode == "2") {
                options.mode = 2;
            } else if (mode == "3") {
                options.mode = 3;
            } else if (mode == "low") {
                options.mode = kModeLow;
            } else if (mode == "full") {
                options.mode = kModeFull;
            } else {
                throw std::invalid_argument(
                    "--mode must be 2, 3, low, full, or both"
                );
            }
        } else if (argument == "--backend") {
            options.backend_explicit = true;
            const std::string backend = value();
            if (backend == "both") {
                options.backend = kBackendBoth;
            } else if (backend == "none") {
                options.backend = kBackendNone;
            } else if (backend == "naive") {
                options.backend = kBackendNaive;
            } else if (backend == "work") {
                options.backend = kBackendWork;
            } else if (backend == "queue") {
                options.backend = kBackendQueue;
            } else {
                throw std::invalid_argument(
                    "--backend must be none, naive, work, queue, or both"
                );
            }
        } else if (argument == "--cpu-check") {
            options.cpu_check = true;
        } else if (argument == "--help" || argument == "-h") {
            std::cout
                << "cubic_form_bench [options]\n"
                << "  --start N              interval start (default 9000000000000)\n"
                << "  --end N                interval end (default 9001000000000)\n"
                << "  --mode 2|3|low|full|both (default full)\n"
                << "                         low keeps v2(p-1)<10; full has no v2 cap\n"
                << "  --backend none|naive|work|queue|both (default both)\n"
                << "                         3-primary plus q=5..43 implementation\n"
                << "  --q-limit N            complete odd-prime projections through N\n"
                << "                         (default 43; exact default 10000;\n"
                << "                         supported range 43..10000)\n"
                << "  --tail-backend q-major|band (default band; 32 primes/band)\n"
                << "  --exact                exhaustive CPU completion of GPU survivors\n"
                << "  --exact-backend direct|rough|compare\n"
                << "                         rough is lossless GPU prefilter (default);\n"
                << "                         compare verifies direct and rough sets\n"
                << "  --cpu-threads N        persistent exact-verification workers\n"
                << "  --cpu-chunk N          dynamic CPU work chunk (default 8)\n"
                << "  --tower-cache N        CPU/GPU odd tower cache (rough exact default\n"
                << "                         100000000; direct default 10000000)\n"
                << "  --checkpoint FILE      atomically save/resume exact progress\n"
                << "  --p-window N           exact-mode numeric p window (0 means one range)\n"
                << "  --window-tiles N       sizing tiles per p window (default 2)\n"
                << "  --checkpoint-seconds N durable cursor interval (0 means every leaf)\n"
                << "  --progress-seconds N   progress output interval (0 means every leaf)\n"
                << "  --deduplicate-exact    sort/deduplicate exact candidates (diagnostic;\n"
                << "                         off by default because repeats are harmless)\n"
                << "  --stop-on-factor       exit successfully after factors are durable\n"
                << "  --cpu-check            compare a <=1M span with cpu_projection_test\n"
                << "  --repeats N            repeats per mode (default 3)\n"
                << "  --tile-rows N           M rows per sizing tile (default 262144;\n"
                << "                         exact targets about 2 leaves)\n"
                << "  --value-capacity N      packed candidates on GPU (default 32000000;\n"
                << "                         exact default 64000000)\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + argument);
        }
    }
    if (options.exact) {
        if (!options.q_limit_explicit) {
            options.q_limit = 10'000;
        }
        if (!options.backend_explicit) {
            options.backend = kBackendQueue;
        }
        if (!options.repeats_explicit) {
            options.repeats = 1;
        }
        if (!options.tile_rows_explicit) {
            // The range-dependent exact default is selected in main after
            // the validated endpoint determines the complete M-row count.
            options.tile_rows = 0;
        }
        if (!options.value_capacity_explicit) {
            options.value_capacity = 64'000'000;
        }
        if (
            !options.tower_cache_explicit &&
            options.exact_backend != kExactBackendDirect
        ) {
            // The GPU easy-chain benefits substantially from having the
            // common Carmichael descendants resident.  This is 50 million
            // uint32_t entries because only odd moduli are stored.
            options.tower_cache = 100'000'000;
        }
    }
    return options;
}

__device__ __forceinline__ u64 floor_sqrt_u64(u64 value) {
    if (value == 0) {
        return 0;
    }
    u64 root = static_cast<u64>(sqrt(static_cast<double>(value)));
    while (root > value / root) {
        --root;
    }
    while (root != ~u64(0)) {
        const u64 next = root + 1;
        if (next > value / next) {
            break;
        }
        root = next;
    }
    return root;
}

__device__ __forceinline__ u64 ceil_sqrt_u64(u64 value) {
    const u64 root = floor_sqrt_u64(value);
    return root * root == value ? root : root + 1;
}

// The signed canonical L is selected by L == 1 (mod 3).  We enumerate A=|L|.
// These positive-A residues are exactly the six canonical cubic conditions
//
// (L,M) mod 12 = (7,1),(7,11),(1,5),(1,7),(4,6),(10,0),
//
// with both signs of L represented without generating a duplicate sign.
__device__ __forceinline__ bool positive_a_residues(
    std::uint32_t m_mod_12,
    std::uint32_t& first,
    std::uint32_t& second
) {
    switch (m_mod_12) {
    case 1:
    case 11:
        first = 5;
        second = 7;
        return true;
    case 5:
    case 7:
        first = 1;
        second = 11;
        return true;
    case 6:
        first = 4;
        second = 8;
        return true;
    case 0:
        first = 2;
        second = 10;
        return true;
    default:
        return false;
    }
}

__device__ __forceinline__ std::uint32_t canonical_l_mod_24(u64 positive_a) {
    const std::uint32_t residue = static_cast<std::uint32_t>(positive_a % 24);
    return positive_a % 3 == 1 ? residue : (24 - residue) % 24;
}

// Cubic plus quartic character conditions in the canonical signed
// representation.  This is required for v2(p-1)>=2.
__device__ __forceinline__ bool quartic_form_keep(u64 positive_a, u64 m) {
    const std::uint32_t l = canonical_l_mod_24(positive_a);
    const std::uint32_t mr = static_cast<std::uint32_t>(m % 24);
    return
        (l == 1 && (mr == 5 || mr == 19)) ||
        (l == 10 && mr == 12) ||
        (l == 13 && (mr == 7 || mr == 17)) ||
        (l == 22 && mr == 0);
}

__device__ __forceinline__ bool wheel_keep(
    const unsigned char* bits,
    std::uint32_t residue
) {
    return ((bits[residue >> 3] >> (residue & 7)) & 1u) != 0;
}

struct FormSequence {
    u64 a = 0;
    u64 p = 0;
    u64 a_max = 0;
    std::uint32_t wheel_residue = 0;
    std::uint32_t wheel_delta = 0;
    bool valid = false;

    __device__ void initialize(
        u64 a_min,
        u64 maximum,
        u64 term,
        std::uint32_t wanted
    ) {
        a = a_min + (wanted + 12 - static_cast<std::uint32_t>(a_min % 12)) % 12;
        a_max = maximum;
        valid = a <= a_max;
        if (!valid) {
            return;
        }
        p = (a * a + term) >> 2;
        wheel_residue = static_cast<std::uint32_t>(p % kFormWheel);
        wheel_delta = static_cast<std::uint32_t>((6 * a + 36) % kFormWheel);
    }

    __device__ __forceinline__ void advance() {
        if (a_max - a < 12) {
            valid = false;
            return;
        }
        p += 6 * a + 36;
        a += 12;
        wheel_residue += wheel_delta;
        if (wheel_residue >= kFormWheel) {
            wheel_residue -= kFormWheel;
        }
        wheel_delta += 72;
        if (wheel_delta >= kFormWheel) {
            wheel_delta -= kFormWheel;
        }
    }
};

struct FormStream {
    FormSequence sequences[2];
    u64 m = 0;

    __device__ bool initialize(u64 m_value, u64 four_lo, u64 four_hi) {
        m = m_value;
        std::uint32_t first = 0;
        std::uint32_t second = 0;
        if (!positive_a_residues(static_cast<std::uint32_t>(m % 12), first, second)) {
            return false;
        }
        const u64 term = 27 * m * m;
        if (term >= four_hi) {
            return false;
        }
        const u64 low_square = four_lo > term ? four_lo - term : 1;
        const u64 high_square = four_hi - 1 - term;
        const u64 square_root_min = ceil_sqrt_u64(low_square);
        const u64 a_min = square_root_min > 1 ? square_root_min : 1;
        const u64 a_max = floor_sqrt_u64(high_square);
        if (a_min > a_max) {
            return false;
        }
        sequences[0].initialize(a_min, a_max, term, first);
        sequences[1].initialize(a_min, a_max, term, second);
        return sequences[0].valid || sequences[1].valid;
    }

    __device__ __forceinline__ bool next(
        u64& p,
        u64& positive_a,
        std::uint32_t& wheel_residue
    ) {
        int selected = -1;
        if (sequences[0].valid && sequences[1].valid) {
            selected = sequences[0].a < sequences[1].a ? 0 : 1;
        } else if (sequences[0].valid) {
            selected = 0;
        } else if (sequences[1].valid) {
            selected = 1;
        } else {
            return false;
        }
        FormSequence& sequence = sequences[selected];
        p = sequence.p;
        positive_a = sequence.a;
        wheel_residue = sequence.wheel_residue;
        sequence.advance();
        return true;
    }
};

__device__ __forceinline__ bool form_candidate_keep(
    u64 p,
    u64 positive_a,
    u64 m,
    std::uint32_t wheel_residue,
    const unsigned char* wheel,
    int maximum_v2
) {
    if (!wheel_keep(wheel, wheel_residue) || p <= 3) {
        return false;
    }
    const int twos = __ffsll(static_cast<long long>(p - 1)) - 1;
    if (twos < 1 || twos > maximum_v2) {
        return false;
    }
    if (twos >= 2 && !quartic_form_keep(positive_a, m)) {
        return false;
    }
    return true;
}

__global__ void form_count_kernel(
    u64 four_lo,
    u64 four_hi,
    u64 m_begin,
    u64 row_count,
    const unsigned char* wheel,
    int maximum_v2,
    u64* counts
) {
    const u64 local = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= row_count) {
        return;
    }
    FormStream stream;
    if (!stream.initialize(m_begin + local, four_lo, four_hi)) {
        counts[local] = 0;
        return;
    }
    u64 count = 0;
    u64 p = 0;
    u64 positive_a = 0;
    std::uint32_t residue = 0;
    while (stream.next(p, positive_a, residue)) {
        count += form_candidate_keep(
            p, positive_a, stream.m, residue, wheel, maximum_v2
        );
    }
    counts[local] = count;
}

__global__ void form_generate_kernel(
    u64 four_lo,
    u64 four_hi,
    u64 m_begin,
    u64 row_count,
    const unsigned char* wheel,
    int maximum_v2,
    const u64* offsets,
    u64* values
) {
    const u64 local = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    FormStream stream;
    bool initialized = false;
    if (local < row_count) {
        initialized = stream.initialize(m_begin + local, four_lo, four_hi);
    }

    u64 warp_base = 0;
    if (lane == 0 && local < row_count) {
        warp_base = offsets[local];
    }
    warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
    u64 emitted = 0;

    for (;;) {
        u64 p = 0;
        u64 positive_a = 0;
        std::uint32_t residue = 0;
        const bool in_range = initialized && stream.next(p, positive_a, residue);
        const bool keep = in_range && form_candidate_keep(
            p, positive_a, stream.m, residue, wheel, maximum_v2
        );
        const unsigned active = __ballot_sync(0xffffffffu, keep);
        const unsigned any_range = __ballot_sync(0xffffffffu, in_range);
        if (any_range == 0) {
            break;
        }
        if (keep) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            const unsigned rank = __popc(active & lower);
            values[warp_base + emitted + rank] = p;
        }
        emitted += __popc(active);
    }
}

__device__ __forceinline__ u64 negative_inverse_mod_r(u64 modulus) {
    u64 inverse = modulus;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        inverse *= u64(2) - modulus * inverse;
    }
    return u64(0) - inverse;
}

__device__ __forceinline__ u64 montgomery_one(u64 modulus) {
    u64 quotient = static_cast<u64>(0x1p64f / static_cast<float>(modulus));
    u64 low = quotient * modulus;
    u64 high = __umul64hi(quotient, modulus);
    if (modulus > (u64(1) << 42)) {
        if (high != 0) {
            low -= modulus;
        }
        u64 result = u64(0) - low;
        if (result >= modulus) {
            result -= modulus;
        }
        if (result >= modulus) {
            result -= modulus;
        }
        return result;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (high != 0) {
            const u64 old = low;
            low -= modulus;
            high -= old < modulus;
        }
    }
    u64 result = u64(0) - low;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (result >= modulus) {
            result -= modulus;
        }
    }
    return result;
}

// Compute either x^2 or 3*x^2 with one Montgomery reduction.  Every
// generated modulus is below 2^62, so 3*modulus fits in 64 bits.
__device__ __forceinline__ u64 montgomery_square_bit(
    u64 value,
    u64 modulus,
    u64 negative_inverse,
    bool times_three
) {
    u64 low = value * value;
    u64 high = __umul64hi(value, value);
    if (times_three) {
        const u64 twice = low + low;
        const u64 carry_one = twice < low;
        const u64 thrice = twice + low;
        const u64 carry_two = thrice < twice;
        low = thrice;
        high = high + high + high + carry_one + carry_two;
    }
    const u64 multiplier = low * negative_inverse;
    u64 result = high + __umul64hi(multiplier, modulus) + (low != 0);
    if (result >= modulus) {
        result -= modulus;
    }
    return result;
}

__device__ __forceinline__ u64 montgomery_multiply(
    u64 left,
    u64 right,
    u64 modulus,
    u64 negative_inverse
) {
    const u64 low = left * right;
    const u64 high = __umul64hi(left, right);
    const u64 multiplier = low * negative_inverse;
    u64 result = high + __umul64hi(multiplier, modulus) + (low != 0);
    if (result >= modulus) {
        result -= modulus;
    }
    return result;
}

__device__ __forceinline__ u64 montgomery_power(
    u64 base,
    u64 exponent,
    u64 modulus,
    u64 negative_inverse,
    u64 one
) {
    u64 result = one;
    while (exponent != 0) {
        if ((exponent & 1) != 0) {
            result = montgomery_multiply(
                result, base, modulus, negative_inverse
            );
        }
        exponent >>= 1;
        if (exponent != 0) {
            base = montgomery_multiply(
                base, base, modulus, negative_inverse
            );
        }
    }
    return result;
}

// Left-to-right fixed-base exponentiation for (-3)^exponent.  A set bit
// maps x to -3*x^2, using one fused REDC and one modular negation.
__device__ __forceinline__ bool adam_two_primary_projection(
    u64 p,
    int twos
) {
    const u64 negative_inverse = negative_inverse_mod_r(p);
    const u64 one = montgomery_one(p);
    const u64 exponent = (p - 1) >> twos;
    u64 result = one;
    const int highest_bit = 63 - __clzll(exponent);
    for (int bit_index = highest_bit; bit_index >= 0; --bit_index) {
        const bool bit = ((exponent >> bit_index) & 1) != 0;
        result = montgomery_square_bit(
            result, p, negative_inverse, bit
        );
        if (bit && result != 0) {
            result = p - result;
        }
    }
    return result == one;
}

template <std::uint32_t Prime, int TableIndex>
__device__ __forceinline__ bool component_projection_required_keep(u64 p) {
    u64 quotient = p - 1;
    int exponent = 0;
    do {
        quotient /= Prime;
        ++exponent;
    } while (quotient % Prime == 0);

    const u64 negative_inverse = negative_inverse_mod_r(p);
    const u64 one = montgomery_one(p);
    u64 two = one + one;
    if (two >= p) {
        two -= p;
    }
    u64 three = two + one;
    if (three >= p) {
        three -= p;
    }
    const u64 target = three == 0 ? 0 : p - three;
    const u64 inverse_two = (one & 1) == 0
        ? one >> 1
        : (one + p) >> 1;
    const u64 tower_residue =
        c_component_tower_mod[TableIndex][exponent - 1];
    const u64 inverse_power = montgomery_power(
        inverse_two, tower_residue, p, negative_inverse, one
    );
    const u64 base = montgomery_multiply(
        target, inverse_power, p, negative_inverse
    );
    return montgomery_power(
        base, quotient, p, negative_inverse, one
    ) == one;
}

__device__ __forceinline__ bool runtime_component_projection_required_keep(
    u64 p,
    std::uint32_t prime,
    const u64* tower_mod
) {
    u64 quotient = p - 1;
    int exponent = 0;
    do {
        quotient /= prime;
        ++exponent;
    } while (quotient % prime == 0);

    const u64 negative_inverse = negative_inverse_mod_r(p);
    const u64 one = montgomery_one(p);
    u64 two = one + one;
    if (two >= p) {
        two -= p;
    }
    u64 three = two + one;
    if (three >= p) {
        three -= p;
    }
    const u64 target = three == 0 ? 0 : p - three;
    const u64 inverse_two = (one & 1) == 0
        ? one >> 1
        : (one + p) >> 1;
    const u64 inverse_power = montgomery_power(
        inverse_two,
        tower_mod[exponent - 1],
        p,
        negative_inverse,
        one
    );
    const u64 base = montgomery_multiply(
        target, inverse_power, p, negative_inverse
    );
    return montgomery_power(
        base, quotient, p, negative_inverse, one
    ) == one;
}

__global__ void adam_projection_compact_kernel(
    const u64* values,
    u64 count,
    u64* projected_values,
    unsigned long long* accepted,
    unsigned long long* generated_by_v2,
    unsigned long long* accepted_by_v2
) {
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = index < count;
        const unsigned in_range_mask = __ballot_sync(0xffffffffu, in_range);
        if (in_range_mask == 0) {
            break;
        }

        u64 p = 0;
        int twos = 0;
        bool keep = false;
        if (in_range) {
            p = values[index];
            twos = __ffsll(static_cast<long long>(p - 1)) - 1;
            keep = adam_two_primary_projection(p, twos);

            const unsigned same_v2 = __match_any_sync(in_range_mask, twos);
            if (lane == __ffs(static_cast<int>(same_v2)) - 1) {
                atomicAdd(
                    generated_by_v2 + twos,
                    static_cast<unsigned long long>(__popc(same_v2))
                );
            }
        }

        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        u64 output_base = 0;
        if (lane == 0 && keep_mask != 0) {
            output_base = atomicAdd(
                accepted,
                static_cast<unsigned long long>(__popc(keep_mask))
            );
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (keep) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            const unsigned rank = __popc(keep_mask & lower);
            projected_values[output_base + rank] = p;

            const unsigned same_v2 = __match_any_sync(keep_mask, twos);
            if (lane == __ffs(static_cast<int>(same_v2)) - 1) {
                atomicAdd(
                    accepted_by_v2 + twos,
                    static_cast<unsigned long long>(__popc(same_v2))
                );
            }
        }
        index += stride;
    }
}

template <std::uint32_t Prime, int TableIndex>
__global__ void component_naive_compact_kernel(
    const u64* input,
    u64 count,
    u64* output,
    unsigned long long* output_count,
    unsigned long long* work_count
) {
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = index < count;
        const unsigned in_range_mask = __ballot_sync(0xffffffffu, in_range);
        if (in_range_mask == 0) {
            break;
        }
        u64 p = 0;
        bool needs_work = false;
        bool keep = false;
        if (in_range) {
            p = input[index];
            needs_work = (p - 1) % Prime == 0;
            keep = !needs_work ||
                component_projection_required_keep<Prime, TableIndex>(p);
        }
        const unsigned work_mask =
            __ballot_sync(0xffffffffu, needs_work);
        if (lane == 0 && work_mask != 0) {
            atomicAdd(
                work_count,
                static_cast<unsigned long long>(__popc(work_mask))
            );
        }
        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        u64 output_base = 0;
        if (lane == 0 && keep_mask != 0) {
            output_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(keep_mask))
            );
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (keep) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[output_base + __popc(keep_mask & lower)] = p;
        }
        index += stride;
    }
}

template <std::uint32_t Prime>
__global__ void component_pack_work_kernel(
    const u64* input,
    u64 count,
    u64* work_indices,
    unsigned long long* work_count
) {
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = index < count;
        const unsigned in_range_mask = __ballot_sync(0xffffffffu, in_range);
        if (in_range_mask == 0) {
            break;
        }
        const bool needs_work =
            in_range && (input[index] - 1) % Prime == 0;
        const unsigned work_mask =
            __ballot_sync(0xffffffffu, needs_work);
        u64 output_base = 0;
        if (lane == 0 && work_mask != 0) {
            output_base = atomicAdd(
                work_count,
                static_cast<unsigned long long>(__popc(work_mask))
            );
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (needs_work) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            work_indices[output_base + __popc(work_mask & lower)] = index;
        }
        index += stride;
    }
}

template <std::uint32_t Prime>
__global__ void component_pack_bypass_queue_kernel(
    const u64* input,
    u64 count,
    u64* output,
    unsigned long long* output_count,
    u64* work_values,
    unsigned long long* work_count
) {
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = index < count;
        const unsigned in_range_mask = __ballot_sync(0xffffffffu, in_range);
        if (in_range_mask == 0) {
            break;
        }
        u64 p = 0;
        bool needs_work = false;
        if (in_range) {
            p = input[index];
            needs_work = (p - 1) % Prime == 0;
        }

        const unsigned bypass_mask =
            __ballot_sync(0xffffffffu, in_range && !needs_work);
        u64 bypass_base = 0;
        if (lane == 0 && bypass_mask != 0) {
            bypass_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(bypass_mask))
            );
        }
        bypass_base = __shfl_sync(0xffffffffu, bypass_base, 0);
        if (in_range && !needs_work) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[bypass_base + __popc(bypass_mask & lower)] = p;
        }

        const unsigned work_mask =
            __ballot_sync(0xffffffffu, needs_work);
        u64 work_base = 0;
        if (lane == 0 && work_mask != 0) {
            work_base = atomicAdd(
                work_count,
                static_cast<unsigned long long>(__popc(work_mask))
            );
        }
        work_base = __shfl_sync(0xffffffffu, work_base, 0);
        if (needs_work) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            work_values[work_base + __popc(work_mask & lower)] = p;
        }
        index += stride;
    }
}

template <std::uint32_t Prime, int TableIndex>
__global__ void component_dense_work_kernel(
    const u64* input,
    const u64* work_indices,
    u64 work_count,
    unsigned char* failed
) {
    u64 work_index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    for (; work_index < work_count; work_index += stride) {
        const u64 input_index = work_indices[work_index];
        if (!component_projection_required_keep<Prime, TableIndex>(
            input[input_index]
        )) {
            failed[input_index] = 1;
        }
    }
}

template <std::uint32_t Prime, int TableIndex>
__global__ void component_dense_queue_kernel(
    const u64* work_values,
    u64 work_count,
    u64* output,
    unsigned long long* output_count
) {
    u64 work_index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = work_index < work_count;
        const unsigned in_range_mask = __ballot_sync(
            0xffffffffu, in_range
        );
        if (in_range_mask == 0) {
            break;
        }
        u64 p = 0;
        bool keep = false;
        if (in_range) {
            p = work_values[work_index];
            keep = component_projection_required_keep<Prime, TableIndex>(p);
        }
        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        u64 output_base = 0;
        if (lane == 0 && keep_mask != 0) {
            output_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(keep_mask))
            );
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (keep) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[output_base + __popc(keep_mask & lower)] = p;
        }
        work_index += stride;
    }
}

__global__ void runtime_component_pack_bypass_queue_kernel(
    const u64* input,
    const unsigned long long* input_count,
    std::uint32_t required_divisor,
    u64* output,
    unsigned long long* output_count,
    u64* work_values,
    unsigned long long* work_count,
    unsigned long long* total_work_count
) {
    const u64 count = *input_count;
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = index < count;
        const unsigned in_range_mask = __ballot_sync(
            0xffffffffu, in_range
        );
        if (in_range_mask == 0) {
            break;
        }
        u64 p = 0;
        bool needs_work = false;
        if (in_range) {
            p = input[index];
            needs_work = (p - 1) % required_divisor == 0;
        }

        const unsigned bypass_mask =
            __ballot_sync(0xffffffffu, in_range && !needs_work);
        u64 bypass_base = 0;
        if (lane == 0 && bypass_mask != 0) {
            bypass_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(bypass_mask))
            );
        }
        bypass_base = __shfl_sync(0xffffffffu, bypass_base, 0);
        if (in_range && !needs_work) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[bypass_base + __popc(bypass_mask & lower)] = p;
        }

        const unsigned work_mask = __ballot_sync(
            0xffffffffu, needs_work
        );
        u64 work_base = 0;
        if (lane == 0 && work_mask != 0) {
            const unsigned long long work =
                static_cast<unsigned long long>(__popc(work_mask));
            work_base = atomicAdd(work_count, work);
            atomicAdd(total_work_count, work);
        }
        work_base = __shfl_sync(0xffffffffu, work_base, 0);
        if (needs_work) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            work_values[work_base + __popc(work_mask & lower)] = p;
        }
        index += stride;
    }
}

__global__ void runtime_component_dense_queue_kernel(
    const u64* work_values,
    const unsigned long long* work_count,
    std::uint32_t prime,
    const u64* tower_mod,
    u64* output,
    unsigned long long* output_count
) {
    const u64 count = *work_count;
    u64 work_index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = work_index < count;
        const unsigned in_range_mask = __ballot_sync(
            0xffffffffu, in_range
        );
        if (in_range_mask == 0) {
            break;
        }
        u64 p = 0;
        bool keep = false;
        if (in_range) {
            p = work_values[work_index];
            keep = runtime_component_projection_required_keep(
                p, prime, tower_mod
            );
        }
        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        u64 output_base = 0;
        if (lane == 0 && keep_mask != 0) {
            output_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(keep_mask))
            );
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (keep) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[output_base + __popc(keep_mask & lower)] = p;
        }
        work_index += stride;
    }
}

__global__ void runtime_component_band_pack_kernel(
    const u64* input,
    const unsigned long long* input_count,
    const std::uint32_t* primes,
    int band_count,
    u64* output,
    unsigned long long* output_count,
    u64* work_items,
    unsigned long long* work_count
) {
    const u64 count = *input_count;
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = index < count;
        const unsigned in_range_mask = __ballot_sync(
            0xffffffffu, in_range
        );
        if (in_range_mask == 0) {
            break;
        }
        u64 p = 0;
        unsigned component_mask = 0;
        if (in_range) {
            p = input[index];
            const u64 p_minus_one = p - 1;
            for (int slot = 0; slot < band_count; ++slot) {
                if (p_minus_one % primes[slot] == 0) {
                    component_mask |= 1u << slot;
                }
            }
        }

        const bool bypass = in_range && component_mask == 0;
        const unsigned bypass_mask =
            __ballot_sync(0xffffffffu, bypass);
        u64 bypass_base = 0;
        if (lane == 0 && bypass_mask != 0) {
            bypass_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(bypass_mask))
            );
        }
        bypass_base = __shfl_sync(0xffffffffu, bypass_base, 0);
        if (bypass) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[bypass_base + __popc(bypass_mask & lower)] = p;
        }

        const bool needs_work = in_range && component_mask != 0;
        const unsigned work_mask = __ballot_sync(
            0xffffffffu, needs_work
        );
        u64 work_base = 0;
        if (lane == 0 && work_mask != 0) {
            work_base = atomicAdd(
                work_count,
                static_cast<unsigned long long>(__popc(work_mask))
            );
        }
        work_base = __shfl_sync(0xffffffffu, work_base, 0);
        if (needs_work) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            const u64 packed =
                (u64(component_mask) << 32) |
                static_cast<std::uint32_t>(index);
            work_items[work_base + __popc(work_mask & lower)] = packed;
        }
        index += stride;
    }
}

__global__ void runtime_component_band_dense_kernel(
    const u64* input,
    const u64* work_items,
    const unsigned long long* work_count,
    const std::uint32_t* primes,
    const u64* tower_mod,
    u64* output,
    unsigned long long* output_count,
    unsigned long long* total_work_count
) {
    const u64 count = *work_count;
    u64 work_index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = work_index < count;
        const unsigned in_range_mask = __ballot_sync(
            0xffffffffu, in_range
        );
        if (in_range_mask == 0) {
            break;
        }
        u64 p = 0;
        bool keep = false;
        unsigned tested = 0;
        if (in_range) {
            const u64 packed = work_items[work_index];
            const std::uint32_t input_index =
                static_cast<std::uint32_t>(packed);
            unsigned component_mask =
                static_cast<unsigned>(packed >> 32);
            p = input[input_index];
            keep = true;
            while (component_mask != 0) {
                const int slot =
                    __ffs(static_cast<int>(component_mask)) - 1;
                component_mask &= component_mask - 1;
                ++tested;
                if (!runtime_component_projection_required_keep(
                    p,
                    primes[slot],
                    tower_mod +
                        std::size_t(slot) *
                        kComponentMaxPrimePowers
                )) {
                    keep = false;
                    break;
                }
            }
        }

        unsigned warp_tested = tested;
        for (int offset = 16; offset != 0; offset >>= 1) {
            warp_tested += __shfl_down_sync(
                0xffffffffu, warp_tested, offset
            );
        }
        if (lane == 0 && warp_tested != 0) {
            atomicAdd(
                total_work_count,
                static_cast<unsigned long long>(warp_tested)
            );
        }

        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        u64 output_base = 0;
        if (lane == 0 && keep_mask != 0) {
            output_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(keep_mask))
            );
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (keep) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[output_base + __popc(keep_mask & lower)] = p;
        }
        work_index += stride;
    }
}

__device__ __forceinline__ void strip_prime_power(
    u64& value,
    std::uint32_t prime
) {
    while (value % prime == 0) {
        value /= prime;
    }
}

__global__ void strip_gpu_covered_cofactor_kernel(
    const u64* values,
    u64 count,
    const std::uint32_t* tail_primes,
    int tail_prime_count,
    u64* cofactors
) {
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    for (; index < count; index += stride) {
        u64 remaining = values[index] - 1;
        remaining >>= __ffsll(
            static_cast<long long>(remaining)
        ) - 1;
        strip_prime_power(remaining, 3);
        strip_prime_power(remaining, 5);
        strip_prime_power(remaining, 7);
        strip_prime_power(remaining, 11);
        strip_prime_power(remaining, 13);
        strip_prime_power(remaining, 17);
        strip_prime_power(remaining, 19);
        strip_prime_power(remaining, 23);
        strip_prime_power(remaining, 29);
        strip_prime_power(remaining, 31);
        strip_prime_power(remaining, 37);
        strip_prime_power(remaining, 41);
        strip_prime_power(remaining, 43);
        for (int prime_index = 0;
             prime_index < tail_prime_count;
             ++prime_index) {
            strip_prime_power(
                remaining, tail_primes[prime_index]
            );
        }
        cofactors[index] = remaining;
    }
}

__global__ void compact_unfailed_kernel(
    const u64* input,
    u64 count,
    const unsigned char* failed,
    u64* output,
    unsigned long long* output_count
) {
    u64 index = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & 31;
    for (;;) {
        const bool in_range = index < count;
        const unsigned in_range_mask = __ballot_sync(0xffffffffu, in_range);
        if (in_range_mask == 0) {
            break;
        }
        const bool keep = in_range && failed[index] == 0;
        const unsigned keep_mask = __ballot_sync(0xffffffffu, keep);
        u64 output_base = 0;
        if (lane == 0 && keep_mask != 0) {
            output_base = atomicAdd(
                output_count,
                static_cast<unsigned long long>(__popc(keep_mask))
            );
        }
        output_base = __shfl_sync(0xffffffffu, output_base, 0);
        if (keep) {
            const unsigned lower = lane == 0 ? 0u : ((1u << lane) - 1u);
            output[output_base + __popc(keep_mask & lower)] = input[index];
        }
        index += stride;
    }
}

struct TailProjectionTable {
    std::vector<std::uint32_t> primes;
    std::vector<u64> tower_mod;
    std::array<u64, kThreeMaxPrimePowers> three_tower_mod{};
    std::uint32_t* device_primes = nullptr;
    u64* device_tower_mod = nullptr;
    u64* device_three_tower_mod = nullptr;

    TailProjectionTable(u64 end, std::uint32_t q_limit) {
        u64 three_power = 1;
        int three_exponent = 0;
        while (three_power <= (end - 1) / 3) {
            if (three_exponent >= kThreeMaxPrimePowers) {
                throw std::runtime_error(
                    "3-primary component exceeds residue table capacity"
                );
            }
            three_power *= 3;
            three_tower_mod[three_exponent] =
                fast2power::tower_mod(three_power);
            ++three_exponent;
        }
        cuda_check(cudaMalloc(
            &device_three_tower_mod,
            three_tower_mod.size() * sizeof(u64)
        ), "cudaMalloc 3-primary tower residues");
        cuda_check(cudaMemcpy(
            device_three_tower_mod,
            three_tower_mod.data(),
            three_tower_mod.size() * sizeof(u64),
            cudaMemcpyHostToDevice
        ), "upload 3-primary tower residues");

        if (q_limit > kComponentPrimes.back()) {
            std::vector<bool> composite(
                static_cast<std::size_t>(q_limit) + 1, false
            );
            for (std::uint32_t value = 2; value <= q_limit; ++value) {
                if (composite[value]) {
                    continue;
                }
                if (value > kComponentPrimes.back()) {
                    primes.push_back(value);
                }
                if (u64(value) * value <= q_limit) {
                    for (
                        std::uint32_t multiple = value * value;
                        multiple <= q_limit;
                        multiple += value
                    ) {
                        composite[multiple] = true;
                    }
                }
            }
        }

        tower_mod.resize(
            primes.size() * kComponentMaxPrimePowers, 0
        );
        for (std::size_t index = 0; index < primes.size(); ++index) {
            const u64 prime = primes[index];
            u64 power = 1;
            int exponent = 0;
            while (power <= (end - 1) / prime) {
                if (exponent >= kComponentMaxPrimePowers) {
                    throw std::runtime_error(
                        "tail component exceeds residue table capacity"
                    );
                }
                power *= prime;
                tower_mod[
                    index * kComponentMaxPrimePowers + exponent
                ] = fast2power::tower_mod(power);
                ++exponent;
            }
        }
        if (!tower_mod.empty()) {
            cuda_check(cudaMalloc(
                &device_primes, primes.size() * sizeof(std::uint32_t)
            ), "cudaMalloc tail primes");
            cuda_check(cudaMemcpy(
                device_primes,
                primes.data(),
                primes.size() * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice
            ), "upload tail primes");
            cuda_check(cudaMalloc(
                &device_tower_mod, tower_mod.size() * sizeof(u64)
            ), "cudaMalloc tail tower residues");
            cuda_check(cudaMemcpy(
                device_tower_mod,
                tower_mod.data(),
                tower_mod.size() * sizeof(u64),
                cudaMemcpyHostToDevice
            ), "upload tail tower residues");
        }
    }

    ~TailProjectionTable() {
        cudaFree(device_three_tower_mod);
        cudaFree(device_tower_mod);
        cudaFree(device_primes);
    }

    TailProjectionTable(const TailProjectionTable&) = delete;
    TailProjectionTable& operator=(const TailProjectionTable&) = delete;

    const u64* device_row(std::size_t index) const {
        return device_tower_mod +
            index * kComponentMaxPrimePowers;
    }
};

struct Workspace {
    u64* counts = nullptr;
    u64* offsets = nullptr;
    u64* values = nullptr;
    u64* projected_values = nullptr;
    u64* work_indices = nullptr;
    unsigned char* failed = nullptr;
    unsigned char* wheel = nullptr;
    unsigned long long* accepted = nullptr;
    unsigned long long* work_count = nullptr;
    unsigned long long* tail_output_count = nullptr;
    unsigned long long* tail_total_work_count = nullptr;
    unsigned long long* generated_by_v2 = nullptr;
    unsigned long long* accepted_by_v2 = nullptr;
    void* scan_temp = nullptr;
    u64 row_capacity = 0;
    u64 value_capacity = 0;
    std::size_t scan_temp_capacity = 0;
    cudaEvent_t begin{};
    cudaEvent_t finish{};

    explicit Workspace(u64 requested_values) : value_capacity(requested_values) {
        std::vector<unsigned char> bits((kFormWheel + 7) / 8, 0xff);
        for (const std::uint32_t prime : {7u, 13u, 19u, 31u}) {
            for (std::uint32_t residue = 0; residue < kFormWheel; residue += prime) {
                bits[residue >> 3] &= static_cast<unsigned char>(
                    ~(1u << (residue & 7))
                );
            }
        }
        cuda_check(cudaMalloc(&wheel, bits.size()), "cudaMalloc wheel");
        cuda_check(cudaMemcpy(
            wheel, bits.data(), bits.size(), cudaMemcpyHostToDevice
        ), "cudaMemcpy wheel");
        cuda_check(cudaMalloc(&values, value_capacity * sizeof(u64)), "cudaMalloc values");
        cuda_check(cudaMalloc(
            &projected_values, value_capacity * sizeof(u64)
        ), "cudaMalloc projected values");
        cuda_check(cudaMalloc(
            &work_indices, value_capacity * sizeof(u64)
        ), "cudaMalloc component work indices");
        cuda_check(cudaMalloc(
            &failed, value_capacity * sizeof(unsigned char)
        ), "cudaMalloc component failure flags");
        cuda_check(cudaMalloc(&accepted, sizeof(unsigned long long)), "cudaMalloc accepted");
        cuda_check(cudaMalloc(
            &work_count, sizeof(unsigned long long)
        ), "cudaMalloc component work count");
        cuda_check(cudaMalloc(
            &tail_output_count, sizeof(unsigned long long)
        ), "cudaMalloc tail output count");
        cuda_check(cudaMalloc(
            &tail_total_work_count, sizeof(unsigned long long)
        ), "cudaMalloc tail total work count");
        cuda_check(cudaMalloc(
            &generated_by_v2,
            kV2HistogramSize * sizeof(unsigned long long)
        ), "cudaMalloc generated v2 histogram");
        cuda_check(cudaMalloc(
            &accepted_by_v2,
            kV2HistogramSize * sizeof(unsigned long long)
        ), "cudaMalloc accepted v2 histogram");
        cuda_check(cudaEventCreate(&begin), "cudaEventCreate begin");
        cuda_check(cudaEventCreate(&finish), "cudaEventCreate finish");
    }

    ~Workspace() {
        if (begin != nullptr) {
            cudaEventDestroy(begin);
        }
        if (finish != nullptr) {
            cudaEventDestroy(finish);
        }
        cudaFree(scan_temp);
        cudaFree(accepted_by_v2);
        cudaFree(generated_by_v2);
        cudaFree(tail_total_work_count);
        cudaFree(tail_output_count);
        cudaFree(work_count);
        cudaFree(accepted);
        cudaFree(wheel);
        cudaFree(failed);
        cudaFree(work_indices);
        cudaFree(projected_values);
        cudaFree(values);
        cudaFree(offsets);
        cudaFree(counts);
    }

    void ensure_rows(u64 rows) {
        if (rows > static_cast<u64>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("tile has too many rows for CUB");
        }
        if (rows > row_capacity) {
            cudaFree(counts);
            cudaFree(offsets);
            cuda_check(cudaMalloc(&counts, rows * sizeof(u64)), "cudaMalloc counts");
            cuda_check(cudaMalloc(&offsets, rows * sizeof(u64)), "cudaMalloc offsets");
            row_capacity = rows;
        }
        std::size_t bytes = 0;
        cuda_check(cub::DeviceScan::ExclusiveSum(
            nullptr, bytes, counts, offsets, static_cast<int>(rows)
        ), "CUB scan sizing");
        if (bytes > scan_temp_capacity) {
            cudaFree(scan_temp);
            cuda_check(cudaMalloc(&scan_temp, bytes), "cudaMalloc scan temp");
            scan_temp_capacity = bytes;
        }
    }
};

struct ComponentStageResult {
    u64 before = 0;
    u64 work_items = 0;
    u64 after = 0;
    double prepare_ms = 0;
    double power_ms = 0;
    double compact_ms = 0;
    double wall_ms = 0;
};

struct TailStageResult {
    u64 before = 0;
    u64 work_items = 0;
    u64 after = 0;
    std::size_t prime_count = 0;
    double gpu_ms = 0;
    double wall_ms = 0;
};

double finish_timed_stage(Workspace& workspace, const char* operation) {
    cuda_check(cudaEventRecord(workspace.finish), operation);
    cuda_check(cudaEventSynchronize(workspace.finish), operation);
    float elapsed = 0;
    cuda_check(cudaEventElapsedTime(
        &elapsed, workspace.begin, workspace.finish
    ), operation);
    return elapsed;
}

void launch_naive_component(
    int component_index,
    int blocks,
    const u64* input,
    u64 count,
    u64* output,
    unsigned long long* output_count,
    unsigned long long* work_count
) {
#define LAUNCH_NAIVE_COMPONENT(slot, prime) \
    case slot: \
        component_naive_compact_kernel<prime, slot> \
            <<<blocks, kProjectionBlockSize>>>( \
                input, count, output, output_count, work_count \
            ); \
        break
    switch (component_index) {
        LAUNCH_NAIVE_COMPONENT(0, 5);
        LAUNCH_NAIVE_COMPONENT(1, 7);
        LAUNCH_NAIVE_COMPONENT(2, 11);
        LAUNCH_NAIVE_COMPONENT(3, 13);
        LAUNCH_NAIVE_COMPONENT(4, 17);
        LAUNCH_NAIVE_COMPONENT(5, 19);
        LAUNCH_NAIVE_COMPONENT(6, 23);
        LAUNCH_NAIVE_COMPONENT(7, 29);
        LAUNCH_NAIVE_COMPONENT(8, 31);
        LAUNCH_NAIVE_COMPONENT(9, 37);
        LAUNCH_NAIVE_COMPONENT(10, 41);
        LAUNCH_NAIVE_COMPONENT(11, 43);
        default:
            throw std::logic_error("invalid component index");
    }
#undef LAUNCH_NAIVE_COMPONENT
}

void launch_pack_component_work(
    int component_index,
    int blocks,
    const u64* input,
    u64 count,
    u64* work_indices,
    unsigned long long* work_count
) {
#define LAUNCH_PACK_COMPONENT(slot, prime) \
    case slot: \
        component_pack_work_kernel<prime> \
            <<<blocks, kProjectionBlockSize>>>( \
                input, count, work_indices, work_count \
            ); \
        break
    switch (component_index) {
        LAUNCH_PACK_COMPONENT(0, 5);
        LAUNCH_PACK_COMPONENT(1, 7);
        LAUNCH_PACK_COMPONENT(2, 11);
        LAUNCH_PACK_COMPONENT(3, 13);
        LAUNCH_PACK_COMPONENT(4, 17);
        LAUNCH_PACK_COMPONENT(5, 19);
        LAUNCH_PACK_COMPONENT(6, 23);
        LAUNCH_PACK_COMPONENT(7, 29);
        LAUNCH_PACK_COMPONENT(8, 31);
        LAUNCH_PACK_COMPONENT(9, 37);
        LAUNCH_PACK_COMPONENT(10, 41);
        LAUNCH_PACK_COMPONENT(11, 43);
        default:
            throw std::logic_error("invalid component index");
    }
#undef LAUNCH_PACK_COMPONENT
}

void launch_dense_component_work(
    int component_index,
    int blocks,
    const u64* input,
    const u64* work_indices,
    u64 work_count,
    unsigned char* failed
) {
#define LAUNCH_DENSE_COMPONENT(slot, prime) \
    case slot: \
        component_dense_work_kernel<prime, slot> \
            <<<blocks, kProjectionBlockSize>>>( \
                input, work_indices, work_count, failed \
            ); \
        break
    switch (component_index) {
        LAUNCH_DENSE_COMPONENT(0, 5);
        LAUNCH_DENSE_COMPONENT(1, 7);
        LAUNCH_DENSE_COMPONENT(2, 11);
        LAUNCH_DENSE_COMPONENT(3, 13);
        LAUNCH_DENSE_COMPONENT(4, 17);
        LAUNCH_DENSE_COMPONENT(5, 19);
        LAUNCH_DENSE_COMPONENT(6, 23);
        LAUNCH_DENSE_COMPONENT(7, 29);
        LAUNCH_DENSE_COMPONENT(8, 31);
        LAUNCH_DENSE_COMPONENT(9, 37);
        LAUNCH_DENSE_COMPONENT(10, 41);
        LAUNCH_DENSE_COMPONENT(11, 43);
        default:
            throw std::logic_error("invalid component index");
    }
#undef LAUNCH_DENSE_COMPONENT
}

void launch_pack_bypass_queue(
    int component_index,
    int blocks,
    const u64* input,
    u64 count,
    u64* output,
    unsigned long long* output_count,
    u64* work_values,
    unsigned long long* work_count
) {
#define LAUNCH_QUEUE_PACK(slot, prime) \
    case slot: \
        component_pack_bypass_queue_kernel<prime> \
            <<<blocks, kProjectionBlockSize>>>( \
                input, count, output, output_count, \
                work_values, work_count \
            ); \
        break
    switch (component_index) {
        LAUNCH_QUEUE_PACK(0, 5);
        LAUNCH_QUEUE_PACK(1, 7);
        LAUNCH_QUEUE_PACK(2, 11);
        LAUNCH_QUEUE_PACK(3, 13);
        LAUNCH_QUEUE_PACK(4, 17);
        LAUNCH_QUEUE_PACK(5, 19);
        LAUNCH_QUEUE_PACK(6, 23);
        LAUNCH_QUEUE_PACK(7, 29);
        LAUNCH_QUEUE_PACK(8, 31);
        LAUNCH_QUEUE_PACK(9, 37);
        LAUNCH_QUEUE_PACK(10, 41);
        LAUNCH_QUEUE_PACK(11, 43);
        default:
            throw std::logic_error("invalid component index");
    }
#undef LAUNCH_QUEUE_PACK
}

void launch_dense_component_queue(
    int component_index,
    int blocks,
    const u64* work_values,
    u64 work_count,
    u64* output,
    unsigned long long* output_count
) {
#define LAUNCH_QUEUE_DENSE(slot, prime) \
    case slot: \
        component_dense_queue_kernel<prime, slot> \
            <<<blocks, kProjectionBlockSize>>>( \
                work_values, work_count, output, output_count \
            ); \
        break
    switch (component_index) {
        LAUNCH_QUEUE_DENSE(0, 5);
        LAUNCH_QUEUE_DENSE(1, 7);
        LAUNCH_QUEUE_DENSE(2, 11);
        LAUNCH_QUEUE_DENSE(3, 13);
        LAUNCH_QUEUE_DENSE(4, 17);
        LAUNCH_QUEUE_DENSE(5, 19);
        LAUNCH_QUEUE_DENSE(6, 23);
        LAUNCH_QUEUE_DENSE(7, 29);
        LAUNCH_QUEUE_DENSE(8, 31);
        LAUNCH_QUEUE_DENSE(9, 37);
        LAUNCH_QUEUE_DENSE(10, 41);
        LAUNCH_QUEUE_DENSE(11, 43);
        default:
            throw std::logic_error("invalid component index");
    }
#undef LAUNCH_QUEUE_DENSE
}

ComponentStageResult run_naive_component_stage(
    Workspace& workspace,
    int component_index,
    const u64* input,
    u64 count,
    u64* output,
    int blocks
) {
    ComponentStageResult stage;
    stage.before = count;
    if (count == 0) {
        return stage;
    }
    const auto wall_begin = std::chrono::steady_clock::now();
    cuda_check(cudaMemset(
        workspace.accepted, 0, sizeof(unsigned long long)
    ), "clear component output count");
    cuda_check(cudaMemset(
        workspace.work_count, 0, sizeof(unsigned long long)
    ), "clear component work count");
    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record naive component begin");
    launch_naive_component(
        component_index,
        blocks,
        input,
        count,
        output,
        workspace.accepted,
        workspace.work_count
    );
    cuda_check(cudaGetLastError(), "naive component kernel");
    stage.power_ms = finish_timed_stage(
        workspace, "naive component elapsed time"
    );
    unsigned long long after = 0;
    unsigned long long work = 0;
    cuda_check(cudaMemcpy(
        &after,
        workspace.accepted,
        sizeof(after),
        cudaMemcpyDeviceToHost
    ), "copy component output count");
    cuda_check(cudaMemcpy(
        &work,
        workspace.work_count,
        sizeof(work),
        cudaMemcpyDeviceToHost
    ), "copy component work count");
    stage.after = after;
    stage.work_items = work;
    stage.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_begin
    ).count();
    return stage;
}

ComponentStageResult run_work_component_stage(
    Workspace& workspace,
    int component_index,
    const u64* input,
    u64 count,
    u64* output,
    int blocks
) {
    ComponentStageResult stage;
    stage.before = count;
    if (count == 0) {
        return stage;
    }
    const auto wall_begin = std::chrono::steady_clock::now();

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record work packing begin");
    cuda_check(cudaMemset(
        workspace.failed, 0, static_cast<std::size_t>(count)
    ), "clear component failure flags");
    cuda_check(cudaMemset(
        workspace.work_count, 0, sizeof(unsigned long long)
    ), "clear component work count");
    launch_pack_component_work(
        component_index,
        blocks,
        input,
        count,
        workspace.work_indices,
        workspace.work_count
    );
    cuda_check(cudaGetLastError(), "pack component work kernel");
    stage.prepare_ms = finish_timed_stage(
        workspace, "component work packing elapsed time"
    );
    unsigned long long work = 0;
    cuda_check(cudaMemcpy(
        &work,
        workspace.work_count,
        sizeof(work),
        cudaMemcpyDeviceToHost
    ), "copy component work count");
    stage.work_items = work;

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record dense component begin");
    if (work != 0) {
        launch_dense_component_work(
            component_index,
            blocks,
            input,
            workspace.work_indices,
            work,
            workspace.failed
        );
        cuda_check(cudaGetLastError(), "dense component work kernel");
    }
    stage.power_ms = finish_timed_stage(
        workspace, "dense component elapsed time"
    );

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record component compaction begin");
    cuda_check(cudaMemset(
        workspace.accepted, 0, sizeof(unsigned long long)
    ), "clear component output count");
    compact_unfailed_kernel
        <<<blocks, kProjectionBlockSize>>>(
            input,
            count,
            workspace.failed,
            output,
            workspace.accepted
        );
    cuda_check(cudaGetLastError(), "compact component survivors kernel");
    stage.compact_ms = finish_timed_stage(
        workspace, "component compaction elapsed time"
    );
    unsigned long long after = 0;
    cuda_check(cudaMemcpy(
        &after,
        workspace.accepted,
        sizeof(after),
        cudaMemcpyDeviceToHost
    ), "copy component output count");
    stage.after = after;
    stage.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_begin
    ).count();
    return stage;
}

ComponentStageResult run_queue_component_stage(
    Workspace& workspace,
    int component_index,
    const u64* input,
    u64 count,
    u64* output,
    int blocks
) {
    ComponentStageResult stage;
    stage.before = count;
    if (count == 0) {
        return stage;
    }
    const auto wall_begin = std::chrono::steady_clock::now();

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record queue packing begin");
    cuda_check(cudaMemset(
        workspace.accepted, 0, sizeof(unsigned long long)
    ), "clear queue output count");
    cuda_check(cudaMemset(
        workspace.work_count, 0, sizeof(unsigned long long)
    ), "clear queue work count");
    launch_pack_bypass_queue(
        component_index,
        blocks,
        input,
        count,
        output,
        workspace.accepted,
        workspace.work_indices,
        workspace.work_count
    );
    cuda_check(cudaGetLastError(), "pack bypass and queue kernel");
    stage.prepare_ms = finish_timed_stage(
        workspace, "queue packing elapsed time"
    );
    unsigned long long work = 0;
    cuda_check(cudaMemcpy(
        &work,
        workspace.work_count,
        sizeof(work),
        cudaMemcpyDeviceToHost
    ), "copy queue work count");
    stage.work_items = work;

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record queue dense component begin");
    if (work != 0) {
        launch_dense_component_queue(
            component_index,
            blocks,
            workspace.work_indices,
            work,
            output,
            workspace.accepted
        );
        cuda_check(cudaGetLastError(), "dense queue component kernel");
    }
    stage.power_ms = finish_timed_stage(
        workspace, "dense queue component elapsed time"
    );
    unsigned long long after = 0;
    cuda_check(cudaMemcpy(
        &after,
        workspace.accepted,
        sizeof(after),
        cudaMemcpyDeviceToHost
    ), "copy queue output count");
    stage.after = after;
    stage.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_begin
    ).count();
    return stage;
}

ComponentStageResult run_three_primary_stage(
    Workspace& workspace,
    const TailProjectionTable& table,
    const u64* input,
    u64 count,
    u64* output,
    int blocks
) {
    ComponentStageResult stage;
    stage.before = count;
    if (count == 0) {
        return stage;
    }
    const auto wall_begin = std::chrono::steady_clock::now();
    unsigned long long device_count = count;
    cuda_check(cudaMemcpy(
        workspace.accepted,
        &device_count,
        sizeof(device_count),
        cudaMemcpyHostToDevice
    ), "initialize 3-primary input count");

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record 3-primary packing begin");
    cuda_check(cudaMemset(
        workspace.tail_output_count, 0, sizeof(unsigned long long)
    ), "clear 3-primary output count");
    cuda_check(cudaMemset(
        workspace.work_count, 0, sizeof(unsigned long long)
    ), "clear 3-primary work count");
    cuda_check(cudaMemset(
        workspace.tail_total_work_count, 0, sizeof(unsigned long long)
    ), "clear 3-primary total work count");
    runtime_component_pack_bypass_queue_kernel
        <<<blocks, kProjectionBlockSize>>>(
            input,
            workspace.accepted,
            9,
            output,
            workspace.tail_output_count,
            workspace.work_indices,
            workspace.work_count,
            workspace.tail_total_work_count
        );
    cuda_check(
        cudaGetLastError(),
        "3-primary pack bypass and queue kernel"
    );
    stage.prepare_ms = finish_timed_stage(
        workspace, "3-primary packing elapsed time"
    );
    unsigned long long work = 0;
    cuda_check(cudaMemcpy(
        &work,
        workspace.work_count,
        sizeof(work),
        cudaMemcpyDeviceToHost
    ), "copy 3-primary work count");
    stage.work_items = work;

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record 3-primary dense begin");
    if (work != 0) {
        runtime_component_dense_queue_kernel
            <<<blocks, kProjectionBlockSize>>>(
                workspace.work_indices,
                workspace.work_count,
                3,
                table.device_three_tower_mod,
                output,
                workspace.tail_output_count
            );
        cuda_check(
            cudaGetLastError(),
            "3-primary dense queue kernel"
        );
    }
    stage.power_ms = finish_timed_stage(
        workspace, "3-primary dense elapsed time"
    );
    unsigned long long after = 0;
    cuda_check(cudaMemcpy(
        &after,
        workspace.tail_output_count,
        sizeof(after),
        cudaMemcpyDeviceToHost
    ), "copy 3-primary output count");
    stage.after = after;
    stage.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_begin
    ).count();
    return stage;
}

TailStageResult run_runtime_tail_q_major_pipeline(
    Workspace& workspace,
    const TailProjectionTable& table,
    u64*& final_values,
    u64 input_count,
    int blocks
) {
    TailStageResult stage;
    stage.before = input_count;
    stage.after = input_count;
    stage.prime_count = table.primes.size();
    if (table.primes.empty() || input_count == 0) {
        return stage;
    }

    const auto wall_begin = std::chrono::steady_clock::now();
    unsigned long long initial_count = input_count;
    cuda_check(cudaMemcpy(
        workspace.accepted,
        &initial_count,
        sizeof(initial_count),
        cudaMemcpyHostToDevice
    ), "initialize tail input count");
    cuda_check(cudaMemset(
        workspace.tail_total_work_count,
        0,
        sizeof(unsigned long long)
    ), "clear tail total work count");

    u64* input = final_values;
    u64* output = input == workspace.projected_values
        ? workspace.values
        : workspace.projected_values;
    unsigned long long* device_input_count = workspace.accepted;
    unsigned long long* device_output_count =
        workspace.tail_output_count;

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record runtime tail begin");
    for (std::size_t index = 0; index < table.primes.size(); ++index) {
        cuda_check(cudaMemset(
            device_output_count, 0, sizeof(unsigned long long)
        ), "clear runtime tail output count");
        cuda_check(cudaMemset(
            workspace.work_count, 0, sizeof(unsigned long long)
        ), "clear runtime tail work count");
        runtime_component_pack_bypass_queue_kernel
            <<<blocks, kProjectionBlockSize>>>(
                input,
                device_input_count,
                table.primes[index],
                output,
                device_output_count,
                workspace.work_indices,
                workspace.work_count,
                workspace.tail_total_work_count
            );
        cuda_check(
            cudaGetLastError(),
            "runtime tail pack bypass and queue kernel"
        );
        runtime_component_dense_queue_kernel
            <<<blocks, kProjectionBlockSize>>>(
                workspace.work_indices,
                workspace.work_count,
                table.primes[index],
                table.device_row(index),
                output,
                device_output_count
            );
        cuda_check(
            cudaGetLastError(),
            "runtime tail dense queue kernel"
        );
        std::swap(input, output);
        std::swap(device_input_count, device_output_count);
    }
    stage.gpu_ms = finish_timed_stage(
        workspace, "runtime tail elapsed time"
    );

    unsigned long long after = 0;
    unsigned long long work = 0;
    cuda_check(cudaMemcpy(
        &after,
        device_input_count,
        sizeof(after),
        cudaMemcpyDeviceToHost
    ), "copy runtime tail output count");
    cuda_check(cudaMemcpy(
        &work,
        workspace.tail_total_work_count,
        sizeof(work),
        cudaMemcpyDeviceToHost
    ), "copy runtime tail total work count");
    stage.after = after;
    stage.work_items = work;
    stage.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_begin
    ).count();
    final_values = input;
    return stage;
}

TailStageResult run_runtime_tail_band_pipeline(
    Workspace& workspace,
    const TailProjectionTable& table,
    u64*& final_values,
    u64 input_count,
    int blocks
) {
    TailStageResult stage;
    stage.before = input_count;
    stage.after = input_count;
    stage.prime_count = table.primes.size();
    if (table.primes.empty() || input_count == 0) {
        return stage;
    }

    const auto wall_begin = std::chrono::steady_clock::now();
    unsigned long long initial_count = input_count;
    cuda_check(cudaMemcpy(
        workspace.accepted,
        &initial_count,
        sizeof(initial_count),
        cudaMemcpyHostToDevice
    ), "initialize band tail input count");
    cuda_check(cudaMemset(
        workspace.tail_total_work_count,
        0,
        sizeof(unsigned long long)
    ), "clear band tail total work count");

    u64* input = final_values;
    u64* output = input == workspace.projected_values
        ? workspace.values
        : workspace.projected_values;
    unsigned long long* device_input_count = workspace.accepted;
    unsigned long long* device_output_count =
        workspace.tail_output_count;

    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record band tail begin");
    for (
        std::size_t begin = 0;
        begin < table.primes.size();
        begin += kTailBandWidth
    ) {
        const int band_count = static_cast<int>(std::min<std::size_t>(
            kTailBandWidth, table.primes.size() - begin
        ));
        cuda_check(cudaMemset(
            device_output_count, 0, sizeof(unsigned long long)
        ), "clear band tail output count");
        cuda_check(cudaMemset(
            workspace.work_count, 0, sizeof(unsigned long long)
        ), "clear band tail work count");
        runtime_component_band_pack_kernel
            <<<blocks, kProjectionBlockSize>>>(
                input,
                device_input_count,
                table.device_primes + begin,
                band_count,
                output,
                device_output_count,
                workspace.work_indices,
                workspace.work_count
            );
        cuda_check(
            cudaGetLastError(),
            "runtime band tail pack kernel"
        );
        runtime_component_band_dense_kernel
            <<<blocks, kProjectionBlockSize>>>(
                input,
                workspace.work_indices,
                workspace.work_count,
                table.device_primes + begin,
                table.device_tower_mod +
                    begin * kComponentMaxPrimePowers,
                output,
                device_output_count,
                workspace.tail_total_work_count
            );
        cuda_check(
            cudaGetLastError(),
            "runtime band tail dense kernel"
        );
        std::swap(input, output);
        std::swap(device_input_count, device_output_count);
    }
    stage.gpu_ms = finish_timed_stage(
        workspace, "runtime band tail elapsed time"
    );

    unsigned long long after = 0;
    unsigned long long work = 0;
    cuda_check(cudaMemcpy(
        &after,
        device_input_count,
        sizeof(after),
        cudaMemcpyDeviceToHost
    ), "copy runtime band tail output count");
    cuda_check(cudaMemcpy(
        &work,
        workspace.tail_total_work_count,
        sizeof(work),
        cudaMemcpyDeviceToHost
    ), "copy runtime band tail total work count");
    stage.after = after;
    stage.work_items = work;
    stage.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_begin
    ).count();
    final_values = input;
    return stage;
}

struct ModeResult {
    u64 generated = 0;
    u64 accepted = 0;
    u64 final_candidates = 0;
    std::array<u64, kV2HistogramSize> generated_by_v2{};
    std::array<u64, kV2HistogramSize> accepted_by_v2{};
    ComponentStageResult three_stage{};
    std::array<ComponentStageResult, kComponentCount> component_stages{};
    TailStageResult tail_stage{};
    std::vector<u64> final_values;
    double count_ms = 0;
    double generate_ms = 0;
    double projection_ms = 0;
    double component_ms = 0;
    double component_wall_ms = 0;
    double wall_ms = 0;
};

void merge_result(ModeResult& destination, const ModeResult& source) {
    destination.generated += source.generated;
    destination.accepted += source.accepted;
    destination.final_candidates += source.final_candidates;
    for (int k = 0; k < kV2HistogramSize; ++k) {
        destination.generated_by_v2[k] += source.generated_by_v2[k];
        destination.accepted_by_v2[k] += source.accepted_by_v2[k];
    }
    destination.count_ms += source.count_ms;
    destination.generate_ms += source.generate_ms;
    destination.projection_ms += source.projection_ms;
    destination.component_ms += source.component_ms;
    destination.component_wall_ms += source.component_wall_ms;
    destination.tail_stage.before += source.tail_stage.before;
    destination.tail_stage.work_items += source.tail_stage.work_items;
    destination.tail_stage.after += source.tail_stage.after;
    destination.tail_stage.prime_count = std::max(
        destination.tail_stage.prime_count,
        source.tail_stage.prime_count
    );
    destination.tail_stage.gpu_ms += source.tail_stage.gpu_ms;
    destination.tail_stage.wall_ms += source.tail_stage.wall_ms;
    destination.three_stage.before += source.three_stage.before;
    destination.three_stage.work_items += source.three_stage.work_items;
    destination.three_stage.after += source.three_stage.after;
    destination.three_stage.prepare_ms += source.three_stage.prepare_ms;
    destination.three_stage.power_ms += source.three_stage.power_ms;
    destination.three_stage.compact_ms += source.three_stage.compact_ms;
    destination.three_stage.wall_ms += source.three_stage.wall_ms;
    destination.final_values.insert(
        destination.final_values.end(),
        source.final_values.begin(),
        source.final_values.end()
    );
    for (int index = 0; index < kComponentCount; ++index) {
        auto& destination_stage = destination.component_stages[index];
        const auto& source_stage = source.component_stages[index];
        destination_stage.before += source_stage.before;
        destination_stage.work_items += source_stage.work_items;
        destination_stage.after += source_stage.after;
        destination_stage.prepare_ms += source_stage.prepare_ms;
        destination_stage.power_ms += source_stage.power_ms;
        destination_stage.compact_ms += source_stage.compact_ms;
        destination_stage.wall_ms += source_stage.wall_ms;
    }
}

u64* run_component_pipeline(
    Workspace& workspace,
    int backend,
    u64* initial_values,
    u64 input_count,
    int sm_count,
    ModeResult& result
) {
    result.final_candidates = input_count;
    if (backend == kBackendNone) {
        return initial_values;
    }
    if (
        backend != kBackendNaive &&
        backend != kBackendWork &&
        backend != kBackendQueue
    ) {
        throw std::logic_error("component pipeline requires one backend");
    }

    const int blocks = sm_count * kProjectionGridMultiplier;
    u64* input = initial_values;
    u64* output = input == workspace.projected_values
        ? workspace.values
        : workspace.projected_values;
    u64 current_count = input_count;
    for (int index = 0; index < kComponentCount; ++index) {
        ComponentStageResult stage;
        if (backend == kBackendNaive) {
            stage = run_naive_component_stage(
                workspace, index, input, current_count, output, blocks
            );
        } else if (backend == kBackendWork) {
            stage = run_work_component_stage(
                workspace, index, input, current_count, output, blocks
            );
        } else {
            stage = run_queue_component_stage(
                workspace, index, input, current_count, output, blocks
            );
        }
        result.component_stages[index] = stage;
        result.component_ms +=
            stage.prepare_ms + stage.power_ms + stage.compact_ms;
        result.component_wall_ms += stage.wall_ms;
        current_count = stage.after;
        std::swap(input, output);
    }
    result.final_candidates = current_count;
    return input;
}

using LeafCallback = std::function<void(
    u64,
    u64,
    const u64*,
    u64
)>;

ModeResult run_tile(
    Workspace& workspace,
    u64 four_lo,
    u64 four_hi,
    u64 m_begin,
    u64 row_count,
    int maximum_v2,
    int backend,
    int tail_backend,
    const TailProjectionTable& tail_table,
    int sm_count,
    bool capture_final_values,
    const LeafCallback& leaf_callback,
    int depth = 0
) {
    if (row_count == 0) {
        return {};
    }
    workspace.ensure_rows(row_count);
    const int blocks = static_cast<int>(
        (row_count + kFormBlockSize - 1) / kFormBlockSize
    );

    ModeResult result;
    cuda_check(cudaEventRecord(workspace.begin), "record count begin");
    form_count_kernel<<<blocks, kFormBlockSize>>>(
        four_lo,
        four_hi,
        m_begin,
        row_count,
        workspace.wheel,
        maximum_v2,
        workspace.counts
    );
    cuda_check(cudaGetLastError(), "form_count_kernel");
    std::size_t scan_bytes = workspace.scan_temp_capacity;
    cuda_check(cub::DeviceScan::ExclusiveSum(
        workspace.scan_temp,
        scan_bytes,
        workspace.counts,
        workspace.offsets,
        static_cast<int>(row_count)
    ), "CUB exclusive scan");
    cuda_check(cudaEventRecord(workspace.finish), "record count finish");
    cuda_check(cudaEventSynchronize(workspace.finish), "synchronize count");
    float elapsed = 0;
    cuda_check(cudaEventElapsedTime(
        &elapsed, workspace.begin, workspace.finish
    ), "count elapsed time");
    result.count_ms = elapsed;

    u64 last_count = 0;
    u64 last_offset = 0;
    cuda_check(cudaMemcpy(
        &last_count,
        workspace.counts + row_count - 1,
        sizeof(u64),
        cudaMemcpyDeviceToHost
    ), "copy last count");
    cuda_check(cudaMemcpy(
        &last_offset,
        workspace.offsets + row_count - 1,
        sizeof(u64),
        cudaMemcpyDeviceToHost
    ), "copy last offset");
    const u64 generated = last_count + last_offset;

    if (generated > workspace.value_capacity) {
        if (row_count <= 1 || depth >= 63) {
            throw std::runtime_error(
                "one M row exceeds --value-capacity; increase the capacity"
            );
        }
        const u64 left = row_count / 2;
        ModeResult split;
        split.count_ms = result.count_ms;
        merge_result(split, run_tile(
            workspace,
            four_lo,
            four_hi,
            m_begin,
            left,
            maximum_v2,
            backend,
            tail_backend,
            tail_table,
            sm_count,
            capture_final_values,
            leaf_callback,
            depth + 1
        ));
        merge_result(split, run_tile(
            workspace,
            four_lo,
            four_hi,
            m_begin + left,
            row_count - left,
            maximum_v2,
            backend,
            tail_backend,
            tail_table,
            sm_count,
            capture_final_values,
            leaf_callback,
            depth + 1
        ));
        return split;
    }

    result.generated = generated;
    cuda_check(cudaEventRecord(workspace.begin), "record generate begin");
    if (generated != 0) {
        form_generate_kernel<<<blocks, kFormBlockSize>>>(
            four_lo,
            four_hi,
            m_begin,
            row_count,
            workspace.wheel,
            maximum_v2,
            workspace.offsets,
            workspace.values
        );
        cuda_check(cudaGetLastError(), "form_generate_kernel");
    }
    cuda_check(cudaEventRecord(workspace.finish), "record generate finish");
    cuda_check(cudaEventSynchronize(workspace.finish), "synchronize generate");
    cuda_check(cudaEventElapsedTime(
        &elapsed, workspace.begin, workspace.finish
    ), "generate elapsed time");
    result.generate_ms = elapsed;

    cuda_check(cudaMemset(
        workspace.accepted, 0, sizeof(unsigned long long)
    ), "clear accepted count");
    cuda_check(cudaMemset(
        workspace.generated_by_v2,
        0,
        kV2HistogramSize * sizeof(unsigned long long)
    ), "clear generated v2 histogram");
    cuda_check(cudaMemset(
        workspace.accepted_by_v2,
        0,
        kV2HistogramSize * sizeof(unsigned long long)
    ), "clear accepted v2 histogram");
    cuda_check(cudaEventRecord(workspace.begin), "record projection begin");
    if (generated != 0) {
        adam_projection_compact_kernel
            <<<sm_count * kProjectionGridMultiplier, kProjectionBlockSize>>>(
                workspace.values,
                generated,
                workspace.projected_values,
                workspace.accepted,
                workspace.generated_by_v2,
                workspace.accepted_by_v2
            );
        cuda_check(cudaGetLastError(), "adam_projection_compact_kernel");
    }
    cuda_check(cudaEventRecord(workspace.finish), "record projection finish");
    cuda_check(cudaEventSynchronize(workspace.finish), "synchronize projection");
    cuda_check(cudaEventElapsedTime(
        &elapsed, workspace.begin, workspace.finish
    ), "projection elapsed time");
    result.projection_ms = elapsed;
    unsigned long long accepted = 0;
    cuda_check(cudaMemcpy(
        &accepted,
        workspace.accepted,
        sizeof(accepted),
        cudaMemcpyDeviceToHost
    ), "copy accepted count");
    result.accepted = accepted;
    cuda_check(cudaMemcpy(
        result.generated_by_v2.data(),
        workspace.generated_by_v2,
        kV2HistogramSize * sizeof(unsigned long long),
        cudaMemcpyDeviceToHost
    ), "copy generated v2 histogram");
    cuda_check(cudaMemcpy(
        result.accepted_by_v2.data(),
        workspace.accepted_by_v2,
        kV2HistogramSize * sizeof(unsigned long long),
        cudaMemcpyDeviceToHost
    ), "copy accepted v2 histogram");
    u64* final_values = workspace.projected_values;
    u64 component_input_count = result.accepted;
    if (backend != kBackendNone) {
        result.three_stage = run_three_primary_stage(
            workspace,
            tail_table,
            workspace.projected_values,
            result.accepted,
            workspace.values,
            sm_count * kProjectionGridMultiplier
        );
        result.component_ms +=
            result.three_stage.prepare_ms +
            result.three_stage.power_ms +
            result.three_stage.compact_ms;
        result.component_wall_ms += result.three_stage.wall_ms;
        final_values = workspace.values;
        component_input_count = result.three_stage.after;
    }
    final_values = run_component_pipeline(
        workspace,
        backend,
        final_values,
        component_input_count,
        sm_count,
        result
    );
    if (backend != kBackendNone) {
        if (tail_backend == kTailBackendQMajor) {
            result.tail_stage = run_runtime_tail_q_major_pipeline(
                workspace,
                tail_table,
                final_values,
                result.final_candidates,
                sm_count * kProjectionGridMultiplier
            );
        } else {
            result.tail_stage = run_runtime_tail_band_pipeline(
                workspace,
                tail_table,
                final_values,
                result.final_candidates,
                sm_count * kProjectionGridMultiplier
            );
        }
        result.final_candidates = result.tail_stage.after;
    }
    if (capture_final_values && result.final_candidates != 0) {
        result.final_values.resize(
            static_cast<std::size_t>(result.final_candidates)
        );
        cuda_check(cudaMemcpy(
            result.final_values.data(),
            final_values,
            result.final_values.size() * sizeof(u64),
            cudaMemcpyDeviceToHost
        ), "copy final values for CPU validation");
    }
    if (leaf_callback) {
        leaf_callback(
            m_begin,
            row_count,
            final_values,
            result.final_candidates
        );
    }
    return result;
}

u64 floor_sqrt_host(u64 value) {
    u64 root = static_cast<u64>(std::sqrt(static_cast<long double>(value)));
    while (root != 0 && root > value / root) {
        --root;
    }
    while (root != std::numeric_limits<u64>::max()) {
        const u64 next = root + 1;
        if (next > value / next) {
            break;
        }
        root = next;
    }
    return root;
}

ModeResult run_mode(
    Workspace& workspace,
    const Options& options,
    int maximum_v2,
    int backend,
    int tail_backend,
    const TailProjectionTable& tail_table,
    int sm_count,
    u64 first_m,
    const LeafCallback& leaf_callback
) {
    const auto wall_begin = std::chrono::steady_clock::now();
    const u64 four_lo = 4 * options.start;
    const u64 four_hi = 4 * options.end;
    const u64 m_max = floor_sqrt_host((four_hi - 2) / 27);
    ModeResult total;
    for (u64 m_begin = first_m; m_begin <= m_max;) {
        const u64 rows = std::min(options.tile_rows, m_max - m_begin + 1);
        merge_result(total, run_tile(
            workspace,
            four_lo,
            four_hi,
            m_begin,
            rows,
            maximum_v2,
            backend,
            tail_backend,
            tail_table,
            sm_count,
            options.cpu_check,
            leaf_callback
        ));
        m_begin += rows;
    }
    total.wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_begin
    ).count();
    return total;
}

void upload_component_tower_table(u64 end) {
    std::array<
        std::array<u64, kComponentMaxPrimePowers>,
        kComponentCount
    > table{};
    for (int index = 0; index < kComponentCount; ++index) {
        const u64 prime = kComponentPrimes[index];
        u64 power = 1;
        int exponent = 0;
        while (
            power <= (end - 1) / prime &&
            exponent < kComponentMaxPrimePowers
        ) {
            power *= prime;
            table[index][exponent] = fast2power::tower_mod(power);
            ++exponent;
        }
    }
    cuda_check(cudaMemcpyToSymbol(
        c_component_tower_mod,
        table.data(),
        sizeof(table)
    ), "upload component tower residues");
}

struct ExactWorkItem {
    fast2power::GpuSurvivor candidate;
    u64 factor_hint = 0;
    bool cofactor_passed_base_two = false;
};

struct ExactBatchResult {
    u64 checked_candidates = 0;
    std::vector<u64> factors;
    double milliseconds = 0;
};

class ExactVerifier {
public:
    ExactVerifier(
        unsigned thread_count,
        std::uint32_t q_limit,
        std::size_t work_chunk
    )
        : q_limit_(q_limit),
          work_chunk_(work_chunk),
          local_factors_(thread_count) {
        workers_.reserve(thread_count);
        for (unsigned index = 0; index < thread_count; ++index) {
            workers_.emplace_back([this, index]() {
                worker_loop(index);
            });
        }
    }

    ~ExactVerifier() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        work_ready_.notify_all();
        for (auto& worker : workers_) {
            worker.join();
        }
    }

    ExactVerifier(const ExactVerifier&) = delete;
    ExactVerifier& operator=(const ExactVerifier&) = delete;

    ExactBatchResult verify(std::vector<ExactWorkItem> candidates) {
        ExactBatchResult result;
        result.checked_candidates = candidates.size();
        const auto begin = std::chrono::steady_clock::now();
        if (candidates.empty()) {
            result.milliseconds =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin
                ).count();
            return result;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            candidates_ = &candidates;
            cursor_.store(0, std::memory_order_relaxed);
            remaining_workers_ = workers_.size();
            for (auto& factors : local_factors_) {
                factors.clear();
            }
            worker_error_ = nullptr;
            ++generation_;
        }
        work_ready_.notify_all();
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_done_.wait(lock, [this]() {
                return remaining_workers_ == 0;
            });
            candidates_ = nullptr;
            if (worker_error_ != nullptr) {
                std::rethrow_exception(worker_error_);
            }
        }

        for (auto& local : local_factors_) {
            result.factors.insert(
                result.factors.end(),
                local.begin(),
                local.end()
            );
        }
        std::sort(result.factors.begin(), result.factors.end());
        result.factors.erase(
            std::unique(result.factors.begin(), result.factors.end()),
            result.factors.end()
        );
        result.milliseconds =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin
            ).count();
        return result;
    }

private:
    void worker_loop(unsigned worker_index) {
        u64 seen_generation = 0;
        for (;;) {
            const std::vector<ExactWorkItem>* candidates =
                nullptr;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                work_ready_.wait(lock, [&]() {
                    return stopping_ || generation_ != seen_generation;
                });
                if (stopping_) {
                    return;
                }
                seen_generation = generation_;
                candidates = candidates_;
            }

            try {
                for (;;) {
                    const std::size_t begin = cursor_.fetch_add(
                        work_chunk_, std::memory_order_relaxed
                    );
                    if (begin >= candidates->size()) {
                        break;
                    }
                    const std::size_t end = std::min(
                        begin + work_chunk_,
                        candidates->size()
                    );
                    for (std::size_t index = begin; index < end; ++index) {
                        const auto item = (*candidates)[index];
                        if (fast2power::is_exact_factor_incremental_hint(
                            item.candidate.p,
                            kComponentCount,
                            q_limit_,
                            item.candidate.cofactor,
                            item.factor_hint,
                            item.cofactor_passed_base_two
                        )) {
                            local_factors_[worker_index].push_back(
                                item.candidate.p
                            );
                        }
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (worker_error_ == nullptr) {
                    worker_error_ = std::current_exception();
                }
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--remaining_workers_ == 0) {
                    work_done_.notify_one();
                }
            }
        }
    }

    std::uint32_t q_limit_;
    std::size_t work_chunk_;
    std::vector<std::thread> workers_;
    std::vector<std::vector<u64>> local_factors_;
    std::atomic<std::size_t> cursor_{0};
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable work_done_;
    const std::vector<ExactWorkItem>* candidates_ = nullptr;
    std::size_t remaining_workers_ = 0;
    u64 generation_ = 0;
    bool stopping_ = false;
    std::exception_ptr worker_error_;
};

struct ExactPipelineJob {
    u64 window_start = 0;
    u64 window_end = 0;
    u64 maximum_m = 0;
    u64 next_m = 0;
    u64 raw_candidates = 0;
    u64 unique_candidates = 0;
    u64 rough_fallbacks = 0;
    bool compare = false;
    std::vector<ExactWorkItem> primary;
    std::vector<ExactWorkItem> direct_comparison;
};

struct ExactPipelineResult {
    u64 window_start = 0;
    u64 window_end = 0;
    u64 maximum_m = 0;
    u64 next_m = 0;
    u64 raw_candidates = 0;
    u64 unique_candidates = 0;
    u64 rough_fallbacks = 0;
    bool compared = false;
    ExactBatchResult primary;
    ExactBatchResult direct_comparison;
};

// One persistent coordinator feeds the persistent ExactVerifier worker pool.
// Keeping one completed/in-flight CPU batch while CUDA prepares the following
// leaf gives a depth-two pipeline without recreating threads per tile.
class ExactBatchPipeline {
public:
    explicit ExactBatchPipeline(ExactVerifier& verifier)
        : verifier_(verifier),
          coordinator_([this]() {
              coordinator_loop();
          }) {}

    ~ExactBatchPipeline() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        state_changed_.notify_all();
        coordinator_.join();
    }

    ExactBatchPipeline(const ExactBatchPipeline&) = delete;
    ExactBatchPipeline& operator=(const ExactBatchPipeline&) = delete;

    void submit(ExactPipelineJob job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (worker_error_ != nullptr) {
                std::rethrow_exception(worker_error_);
            }
            if (has_job_ || running_ || has_result_) {
                throw std::logic_error(
                    "exact pipeline already has a pending batch"
                );
            }
            job_ = std::move(job);
            has_job_ = true;
        }
        state_changed_.notify_all();
    }

    ExactPipelineResult take() {
        std::unique_lock<std::mutex> lock(mutex_);
        state_changed_.wait(lock, [this]() {
            return has_result_ || worker_error_ != nullptr;
        });
        if (worker_error_ != nullptr) {
            std::rethrow_exception(worker_error_);
        }
        ExactPipelineResult result = std::move(result_);
        has_result_ = false;
        lock.unlock();
        state_changed_.notify_all();
        return result;
    }

private:
    void coordinator_loop() {
        for (;;) {
            ExactPipelineJob job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                state_changed_.wait(lock, [this]() {
                    return stopping_ || has_job_;
                });
                if (stopping_) {
                    return;
                }
                job = std::move(job_);
                has_job_ = false;
                running_ = true;
            }

            try {
                ExactPipelineResult result;
                result.window_start = job.window_start;
                result.window_end = job.window_end;
                result.maximum_m = job.maximum_m;
                result.next_m = job.next_m;
                result.raw_candidates = job.raw_candidates;
                result.unique_candidates = job.unique_candidates;
                result.rough_fallbacks = job.rough_fallbacks;
                result.compared = job.compare;
                if (job.compare) {
                    result.direct_comparison = verifier_.verify(
                        std::move(job.direct_comparison)
                    );
                }
                result.primary = verifier_.verify(
                    std::move(job.primary)
                );
                if (
                    result.compared &&
                    result.primary.factors !=
                        result.direct_comparison.factors
                ) {
                    throw std::runtime_error(
                        "direct and rough exact factor sets differ at M=" +
                        std::to_string(result.next_m)
                    );
                }
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    result_ = std::move(result);
                    running_ = false;
                    has_result_ = true;
                }
                state_changed_.notify_all();
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    running_ = false;
                    worker_error_ = std::current_exception();
                }
                state_changed_.notify_all();
            }
        }
    }

    ExactVerifier& verifier_;
    std::thread coordinator_;
    std::mutex mutex_;
    std::condition_variable state_changed_;
    ExactPipelineJob job_;
    ExactPipelineResult result_;
    bool has_job_ = false;
    bool running_ = false;
    bool has_result_ = false;
    bool stopping_ = false;
    std::exception_ptr worker_error_;
};

struct ExactSearchStats {
    u64 leaf_batches = 0;
    u64 gpu_candidates = 0;
    u64 unique_candidates = 0;
    u64 cpu_checked = 0;
    u64 comparison_checked = 0;
    u64 factors = 0;
    u64 rough_rejected_cached = 0;
    u64 rough_rejected_factored = 0;
    u64 rough_fallback_invalid = 0;
    u64 rough_fallback_cached_pass = 0;
    u64 rough_fallback_base_two_pass = 0;
    u64 rough_fallback_rho_failure = 0;
    u64 rough_fallback_factored_pass = 0;
    u64 easy_input = 0;
    u64 easy_eligible = 0;
    u64 easy_rejected = 0;
    u64 easy_certified_pass = 0;
    u64 easy_fallback_passthrough = 0;
    u64 easy_fallback_invalid = 0;
    u64 easy_fallback_not_prime = 0;
    u64 easy_fallback_factor_failure = 0;
    u64 easy_fallback_capacity = 0;
    u64 easy_rho_calls = 0;
    double strip_ms = 0;
    double transfer_ms = 0;
    double normalize_ms = 0;
    double rough_gpu_ms = 0;
    double rough_wall_ms = 0;
    double easy_gpu_ms = 0;
    double easy_wall_ms = 0;
    double cpu_ms = 0;
    double comparison_cpu_ms = 0;
};

std::vector<fast2power::GpuSurvivor> copy_exact_survivors(
    Workspace& workspace,
    const TailProjectionTable& table,
    const u64* device_values,
    u64 count,
    int blocks,
    ExactSearchStats& stats
) {
    if (count == 0) {
        return {};
    }
    cuda_check(cudaEventRecord(
        workspace.begin
    ), "record exact cofactor strip begin");
    strip_gpu_covered_cofactor_kernel
        <<<blocks, kProjectionBlockSize>>>(
            device_values,
            count,
            table.device_primes,
            static_cast<int>(table.primes.size()),
            workspace.work_indices
        );
    cuda_check(
        cudaGetLastError(),
        "strip GPU-covered cofactor kernel"
    );
    stats.strip_ms += finish_timed_stage(
        workspace, "exact cofactor strip elapsed time"
    );

    const auto transfer_begin = std::chrono::steady_clock::now();
    std::vector<u64> values(static_cast<std::size_t>(count));
    std::vector<u64> cofactors(static_cast<std::size_t>(count));
    cuda_check(cudaMemcpy(
        values.data(),
        device_values,
        values.size() * sizeof(u64),
        cudaMemcpyDeviceToHost
    ), "copy exact candidate values");
    cuda_check(cudaMemcpy(
        cofactors.data(),
        workspace.work_indices,
        cofactors.size() * sizeof(u64),
        cudaMemcpyDeviceToHost
    ), "copy exact candidate cofactors");
    stats.transfer_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - transfer_begin
    ).count();

    std::vector<fast2power::GpuSurvivor> candidates(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        candidates[index] = {values[index], cofactors[index]};
    }
    return candidates;
}

void normalize_exact_survivors(
    std::vector<fast2power::GpuSurvivor>& candidates,
    ExactSearchStats& stats
) {
    const auto begin = std::chrono::steady_clock::now();
    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const auto& left, const auto& right) {
            return left.p < right.p ||
                (left.p == right.p &&
                 left.cofactor < right.cofactor);
        }
    );
    for (std::size_t index = 1; index < candidates.size(); ++index) {
        if (
            candidates[index - 1].p == candidates[index].p &&
            candidates[index - 1].cofactor != candidates[index].cofactor
        ) {
            throw std::runtime_error(
                "duplicate exact candidate has inconsistent cofactor"
            );
        }
    }
    candidates.erase(
        std::unique(
            candidates.begin(),
            candidates.end(),
            [](const auto& left, const auto& right) {
                return left.p == right.p;
            }
        ),
        candidates.end()
    );
    stats.normalize_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin
    ).count();
}

std::vector<ExactWorkItem> make_direct_exact_work(
    const std::vector<fast2power::GpuSurvivor>& candidates
) {
    std::vector<ExactWorkItem> work;
    work.reserve(candidates.size());
    for (const auto candidate : candidates) {
        work.push_back({candidate, 0, false});
    }
    return work;
}

std::vector<ExactWorkItem> make_rough_exact_work(
    const std::vector<fast2power::GpuRoughFallback>& fallbacks
) {
    std::vector<ExactWorkItem> work;
    work.reserve(fallbacks.size());
    for (const auto& fallback : fallbacks) {
        work.push_back({
            fallback.candidate,
            fallback.factor_hint,
            fallback.reason ==
                fast2power::GpuRoughFallbackReason::
                    base_two_probable_prime
        });
    }
    return work;
}

void merge_rough_stats(
    ExactSearchStats& total,
    const fast2power::GpuRoughFilterStats& batch
) {
    total.rough_rejected_cached += batch.rejected_cached;
    total.rough_rejected_factored += batch.rejected_factored;
    total.rough_fallback_invalid += batch.fallback_invalid;
    total.rough_fallback_cached_pass +=
        batch.fallback_cached_pass;
    total.rough_fallback_base_two_pass +=
        batch.fallback_base_two_pass;
    total.rough_fallback_rho_failure +=
        batch.fallback_rho_failure;
    total.rough_fallback_factored_pass +=
        batch.fallback_factored_pass;
    total.rough_gpu_ms += batch.milliseconds;
    total.rough_wall_ms += batch.wall_milliseconds;
}

void merge_easy_stats(
    ExactSearchStats& total,
    const fast2power::GpuEasyChainStats& batch
) {
    total.easy_input += batch.input_count;
    total.easy_eligible += batch.eligible_count;
    total.easy_rejected += batch.rejected;
    total.easy_certified_pass += batch.certified_pass;
    total.easy_fallback_passthrough +=
        batch.fallback_passthrough;
    total.easy_fallback_invalid += batch.fallback_invalid;
    total.easy_fallback_not_prime += batch.fallback_not_prime;
    total.easy_fallback_factor_failure +=
        batch.fallback_factor_failure;
    total.easy_fallback_capacity += batch.fallback_capacity;
    total.easy_rho_calls += batch.rho_calls;
    total.easy_gpu_ms += batch.milliseconds;
    total.easy_wall_ms += batch.wall_milliseconds;
}

void sync_file_contents(const std::filesystem::path& path) {
#if defined(_WIN32)
    const HANDLE handle = CreateFileW(
        path.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr
    );
    if (handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(
            "cannot open " + path.string() +
            " for durable sync (Win32 error " +
            std::to_string(GetLastError()) + ')'
        );
    }
    const bool flushed = FlushFileBuffers(handle) != 0;
    const DWORD flush_error = flushed ? ERROR_SUCCESS : GetLastError();
    const bool closed = CloseHandle(handle) != 0;
    const DWORD close_error = closed ? ERROR_SUCCESS : GetLastError();
    if (!flushed || !closed) {
        const DWORD error = !flushed ? flush_error : close_error;
        throw std::runtime_error(
            "cannot durably sync " + path.string() +
            " (Win32 error " + std::to_string(error) + ')'
        );
    }
#else
    const int descriptor = ::open(
        path.c_str(), O_RDWR | O_CLOEXEC
    );
    if (descriptor < 0) {
        throw std::runtime_error(
            "cannot open " + path.string() +
            " for durable sync: " + std::strerror(errno)
        );
    }
    int saved_error = 0;
    if (::fsync(descriptor) != 0) {
        saved_error = errno;
    }
    if (::close(descriptor) != 0 && saved_error == 0) {
        saved_error = errno;
    }
    if (saved_error != 0) {
        throw std::runtime_error(
            "cannot durably sync " + path.string() +
            ": " + std::strerror(saved_error)
        );
    }
#endif
}

void sync_parent_directory(const std::filesystem::path& path) {
#if !defined(_WIN32)
    std::filesystem::path parent = path.parent_path();
    if (parent.empty()) {
        parent = ".";
    }
    const int descriptor = ::open(
        parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC
    );
    if (descriptor < 0) {
        throw std::runtime_error(
            "cannot open checkpoint directory " + parent.string() +
            " for durable sync: " + std::strerror(errno)
        );
    }
    int saved_error = 0;
    if (::fsync(descriptor) != 0) {
        saved_error = errno;
    }
    if (::close(descriptor) != 0 && saved_error == 0) {
        saved_error = errno;
    }
    if (saved_error != 0) {
        throw std::runtime_error(
            "cannot durably sync checkpoint directory " +
            parent.string() + ": " + std::strerror(saved_error)
        );
    }
#else
    (void)path;
#endif
}

struct ExactCheckpoint {
    u64 window_start = 0;
    u64 next_m = 1;
};

struct StopAfterFactor {};

u64 configured_tile_rows(const Options& options) {
    return options.tile_rows_explicit ? options.tile_rows : 0;
}

void save_exact_checkpoint(
    const std::string& path,
    const ExactCheckpoint& checkpoint,
    const Options& options
) {
    if (path.empty()) {
        return;
    }
    const std::filesystem::path target(path);
    const std::filesystem::path temporary = target.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::trunc);
        if (!output) {
            throw std::runtime_error(
                "cannot write checkpoint " + temporary.string()
            );
        }
        if (options.p_window == 0) {
            output << "cubic-form-exact-v1 "
                   << checkpoint.next_m << ' '
                   << options.start << ' '
                   << options.end << ' '
                   << options.q_limit << '\n';
        } else {
            output << "cubic-form-exact-window-v2 "
                   << options.start << ' '
                   << options.end << ' '
                   << options.p_window << ' '
                   << checkpoint.window_start << ' '
                   << checkpoint.next_m << ' '
                   << options.q_limit << ' '
                   << options.backend << ' '
                   << options.tail_backend << ' '
                   << options.exact_backend << ' '
                   << options.tower_cache << ' '
                   << configured_tile_rows(options) << ' '
                   << options.window_tiles << ' '
                   << options.value_capacity << ' '
                   << static_cast<int>(options.deduplicate_exact)
                   << '\n';
        }
        output.flush();
        if (!output) {
            throw std::runtime_error(
                "cannot flush checkpoint " + temporary.string()
            );
        }
    }
    sync_file_contents(temporary);
#if defined(_WIN32)
    if (!MoveFileExW(
            temporary.c_str(),
            target.c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
        )) {
        throw std::runtime_error(
            "cannot atomically replace checkpoint " +
            target.string() + " (Win32 error " +
            std::to_string(GetLastError()) + ')'
        );
    }
#else
    std::filesystem::rename(temporary, target);
    sync_parent_directory(target);
#endif
}

ExactCheckpoint load_exact_checkpoint(
    const std::string& path,
    const Options& options,
    u64 maximum_m
) {
    if (path.empty() || !std::filesystem::exists(path)) {
        return {options.start, 1};
    }
    std::ifstream input(path);
    std::string version;
    if (!(input >> version)) {
        throw std::runtime_error("invalid exact checkpoint");
    }

    ExactCheckpoint checkpoint;
    if (options.p_window == 0) {
        u64 start = 0;
        u64 end = 0;
        std::uint32_t q_limit = 0;
        if (
            version != "cubic-form-exact-v1" ||
            !(input >> checkpoint.next_m >> start >> end >> q_limit)
        ) {
            throw std::runtime_error("invalid exact checkpoint");
        }
        checkpoint.window_start = options.start;
        if (
            start != options.start ||
            end != options.end ||
            q_limit != options.q_limit
        ) {
            throw std::runtime_error(
                "exact checkpoint configuration does not match this run"
            );
        }
        if (
            checkpoint.next_m < 1 ||
            checkpoint.next_m > maximum_m + 1
        ) {
            throw std::runtime_error(
                "exact checkpoint next M row is out of range"
            );
        }
    } else {
        u64 start = 0;
        u64 end = 0;
        u64 p_window = 0;
        std::uint32_t q_limit = 0;
        int backend = 0;
        int tail_backend = 0;
        int exact_backend = 0;
        std::uint32_t tower_cache = 0;
        u64 tile_rows = 0;
        u64 window_tiles = 0;
        u64 value_capacity = 0;
        int deduplicate = 0;
        if (
            version != "cubic-form-exact-window-v2" ||
            !(
                input >> start >> end >> p_window >>
                checkpoint.window_start >> checkpoint.next_m >>
                q_limit >> backend >> tail_backend >> exact_backend >>
                tower_cache >> tile_rows >> window_tiles >>
                value_capacity >>
                deduplicate
            )
        ) {
            throw std::runtime_error("invalid exact window checkpoint");
        }
        if (
            start != options.start ||
            end != options.end ||
            p_window != options.p_window ||
            q_limit != options.q_limit ||
            backend != options.backend ||
            tail_backend != options.tail_backend ||
            exact_backend != options.exact_backend ||
            tower_cache != options.tower_cache ||
            tile_rows != configured_tile_rows(options) ||
            window_tiles != options.window_tiles ||
            value_capacity != options.value_capacity ||
            deduplicate !=
                static_cast<int>(options.deduplicate_exact)
        ) {
            throw std::runtime_error(
                "exact window checkpoint configuration does not match this run"
            );
        }
        if (
            checkpoint.window_start < options.start ||
            checkpoint.window_start > options.end ||
            (
                checkpoint.window_start != options.end &&
                (checkpoint.window_start - options.start) %
                    options.p_window != 0
            )
        ) {
            throw std::runtime_error(
                "exact checkpoint p window is out of range or misaligned"
            );
        }
        if (checkpoint.window_start == options.end) {
            if (checkpoint.next_m != 1) {
                throw std::runtime_error(
                    "completed exact checkpoint must use next M row 1"
                );
            }
        } else {
            const u64 remaining =
                options.end - checkpoint.window_start;
            const u64 window_end =
                checkpoint.window_start +
                std::min(options.p_window, remaining);
            const u64 window_maximum_m = floor_sqrt_host(
                (4 * window_end - 2) / 27
            );
            if (
                checkpoint.next_m < 1 ||
                checkpoint.next_m > window_maximum_m
            ) {
                throw std::runtime_error(
                    "exact checkpoint next M row is out of range"
                );
            }
        }
    }

    std::string trailing;
    if (input >> trailing) {
        throw std::runtime_error("invalid trailing exact checkpoint data");
    }
    return checkpoint;
}

const char* backend_name(int backend) {
    switch (backend) {
    case kBackendNone:
        return "none";
    case kBackendNaive:
        return "naive";
    case kBackendWork:
        return "work";
    case kBackendQueue:
        return "queue";
    default:
        return "invalid";
    }
}

const char* tail_backend_name(int backend) {
    return backend == kTailBackendQMajor ? "q-major" : "band32";
}

const char* exact_backend_name(int backend) {
    switch (backend) {
    case kExactBackendDirect:
        return "direct";
    case kExactBackendRough:
        return "rough";
    case kExactBackendCompare:
        return "compare";
    default:
        return "invalid";
    }
}

bool cpu_three_primary_keep(
    u64 p,
    const TailProjectionTable& table
) {
    u64 quotient = p - 1;
    if (quotient % 9 != 0) {
        return true;
    }
    int exponent = 0;
    do {
        quotient /= 3;
        ++exponent;
    } while (quotient % 3 == 0);
    const u64 inverse_two = (p + 1) / 2;
    const u64 inverse_power = fast2power::pow_mod(
        inverse_two,
        table.three_tower_mod[exponent - 1],
        p
    );
    const u64 triple = (3 * inverse_power) % p;
    const u64 base = triple == 0 ? 0 : p - triple;
    return fast2power::pow_mod(base, quotient, p) == 1;
}

void validate_against_cpu_projection(
    const Options& options,
    int backend,
    const TailProjectionTable& tail_table,
    const ModeResult& result
) {
    if (backend == kBackendNone) {
        return;
    }
    std::vector<u64> current;
    const u64 adjustment =
        (1 + 6 - static_cast<u64>(options.start % 6)) % 6;
    for (u64 p = options.start + adjustment; p < options.end; p += 6) {
        if (fast2power::cpu_projection_test(p, 0, 43)) {
            if (!fast2power::is_prime(p)) {
                throw std::runtime_error(
                    "--cpu-check range contains a composite base survivor; "
                    "choose a smaller validation range"
                );
            }
            current.push_back(p);
        }
    }
    if (current.size() != result.accepted) {
        throw std::runtime_error(
            "CPU base count " + std::to_string(current.size()) +
            " differs from GPU Adam form representations " +
            std::to_string(result.accepted) +
            "; use the documented [2^40,2^40+1M) validation range"
        );
    }

    u64 three_work = 0;
    std::vector<u64> after_three;
    after_three.reserve(current.size());
    for (const u64 p : current) {
        three_work += (p - 1) % 9 == 0;
        if (cpu_three_primary_keep(p, tail_table)) {
            after_three.push_back(p);
        }
    }
    if (
        result.three_stage.before != current.size() ||
        result.three_stage.work_items != three_work ||
        result.three_stage.after != after_three.size()
    ) {
        throw std::runtime_error(
            "CPU/GPU mismatch at q=3^e, e>=2: CPU " +
            std::to_string(current.size()) + '/' +
            std::to_string(three_work) + '/' +
            std::to_string(after_three.size()) + ", GPU " +
            std::to_string(result.three_stage.before) + '/' +
            std::to_string(result.three_stage.work_items) + '/' +
            std::to_string(result.three_stage.after)
        );
    }
    current.swap(after_three);

    for (int index = 0; index < kComponentCount; ++index) {
        u64 work = 0;
        std::vector<u64> next;
        next.reserve(current.size());
        for (const u64 p : current) {
            work += (p - 1) % kComponentPrimes[index] == 0;
            if (fast2power::cpu_projection_test(p, index + 1, 43)) {
                next.push_back(p);
            }
        }
        const auto& gpu = result.component_stages[index];
        if (
            gpu.before != current.size() ||
            gpu.work_items != work ||
            gpu.after != next.size()
        ) {
            throw std::runtime_error(
                "CPU/GPU mismatch at q=" +
                std::to_string(kComponentPrimes[index]) +
                ": CPU " + std::to_string(current.size()) + '/' +
                std::to_string(work) + '/' +
                std::to_string(next.size()) + ", GPU " +
                std::to_string(gpu.before) + '/' +
                std::to_string(gpu.work_items) + '/' +
                std::to_string(gpu.after)
            );
        }
        current.swap(next);
    }

    const u64 tail_before = current.size();
    u64 tail_work = 0;
    for (const std::uint32_t prime : tail_table.primes) {
        std::vector<u64> next;
        next.reserve(current.size());
        for (const u64 p : current) {
            tail_work += (p - 1) % prime == 0;
            if (fast2power::cpu_projection_test(
                p,
                kComponentCount,
                prime
            )) {
                next.push_back(p);
            }
        }
        current.swap(next);
    }
    if (
        result.tail_stage.before != tail_before ||
        result.tail_stage.work_items != tail_work ||
        result.tail_stage.after != current.size() ||
        result.tail_stage.prime_count != tail_table.primes.size()
    ) {
        throw std::runtime_error(
            "CPU/GPU mismatch in q>43 tail: CPU " +
            std::to_string(tail_before) + '/' +
            std::to_string(tail_work) + '/' +
            std::to_string(current.size()) + ", GPU " +
            std::to_string(result.tail_stage.before) + '/' +
            std::to_string(result.tail_stage.work_items) + '/' +
            std::to_string(result.tail_stage.after)
        );
    }

    std::sort(current.begin(), current.end());
    std::vector<u64> gpu_values = result.final_values;
    std::sort(gpu_values.begin(), gpu_values.end());
    if (gpu_values != current) {
        throw std::runtime_error(
            "CPU/GPU final candidate sets differ after q-limit " +
            std::to_string(options.q_limit)
        );
    }
    std::cout << "  CPU cpu_projection_test check: PASS ("
              << result.accepted << " -> "
              << result.three_stage.after << " -> "
              << result.final_candidates
              << ", exact final set)\n";
}

void print_result(
    const Options& options,
    int maximum_v2,
    int backend,
    int repeat,
    const ModeResult& result
) {
    const double seconds = result.wall_ms * 1e-3;
    const double interval_rate = double(options.end - options.start) / seconds / 1e9;
    const double generated_rate = double(result.generated) / seconds / 1e9;
    const double accepted_rate = double(result.accepted) / seconds / 1e9;
    const double final_rate =
        double(result.final_candidates) / seconds / 1e9;
    const double stage_zero_seconds =
        (result.count_ms + result.generate_ms) * 1e-3;
    const double stage_zero_rate = stage_zero_seconds == 0
        ? 0
        : double(options.end - options.start) / stage_zero_seconds / 1e9;
    const double coverage_fraction = maximum_v2 >= kModeFull
        ? 1.0
        : 1.0 - std::ldexp(1.0, -maximum_v2);
    const char* label = maximum_v2 == kModeLow
        ? "low(k<10)"
        : (maximum_v2 >= kModeFull ? "full" : nullptr);
    if (label != nullptr) {
        std::cout << label;
    } else {
        std::cout << "k<=" << maximum_v2;
    }
    std::cout << " backend=" << backend_name(backend)
              << " run " << repeat
              << ": " << std::fixed << std::setprecision(3)
              << interval_rate << " Gint/s total, "
              << stage_zero_rate << " Gint/s stage0, "
              << generated_rate << " Grepresentation/s generated, "
              << accepted_rate << " Grepresentation/s Adam, "
              << final_rate << " Grepresentation/s final"
              << ", nominal-effective=" << interval_rate * coverage_fraction
              << " Gint/s"
              << ", generated/Adam/final=" << result.generated
              << '/' << result.accepted
              << '/' << result.final_candidates
              << ", v2={";
    bool first = true;
    for (int k = 1; k < kV2HistogramSize; ++k) {
        if (result.generated_by_v2[k] == 0) {
            continue;
        }
        if (!first) {
            std::cout << ',';
        }
        first = false;
        std::cout << k << ':' << result.generated_by_v2[k]
                  << '/' << result.accepted_by_v2[k];
    }
    std::cout << '}';
    std::cout << " (wall " << std::setprecision(2) << result.wall_ms
              << " ms; count " << result.count_ms
              << ", pack " << result.generate_ms
              << ", Adam+compact " << result.projection_ms
              << ", components gpu/wall "
              << result.component_ms << '/'
              << result.component_wall_ms
              << ", tail gpu/wall "
              << result.tail_stage.gpu_ms << '/'
              << result.tail_stage.wall_ms << " ms)\n";
    if (backend != kBackendNone) {
        const auto& three = result.three_stage;
        double cumulative_gpu =
            three.prepare_ms + three.power_ms + three.compact_ms;
        double cumulative_wall = three.wall_ms;
        std::cout << "  q=3^e(e>=2) before/work/after="
                  << three.before << '/' << three.work_items
                  << '/' << three.after
                  << " ms(pack/pow/compact)="
                  << std::setprecision(3)
                  << three.prepare_ms << '/'
                  << three.power_ms << '/'
                  << three.compact_ms
                  << " stage-wall=" << three.wall_ms
                  << " cumulative-gpu/wall="
                  << cumulative_gpu << '/' << cumulative_wall << '\n';
        for (int index = 0; index < kComponentCount; ++index) {
            const auto& stage = result.component_stages[index];
            const double stage_ms =
                stage.prepare_ms + stage.power_ms + stage.compact_ms;
            cumulative_gpu += stage_ms;
            cumulative_wall += stage.wall_ms;
            std::cout << "  q=" << kComponentPrimes[index]
                      << " before/work/after="
                      << stage.before << '/' << stage.work_items
                      << '/' << stage.after
                      << " ms(pack/pow/compact)="
                      << std::setprecision(3)
                      << stage.prepare_ms << '/'
                      << stage.power_ms << '/'
                      << stage.compact_ms
                      << " stage-wall=" << stage.wall_ms
                      << " cumulative-gpu/wall="
                      << cumulative_gpu << '/' << cumulative_wall << '\n';
        }
        if (result.tail_stage.prime_count != 0) {
            const auto& tail = result.tail_stage;
            std::cout << "  tail[" << tail_backend_name(
                          options.tail_backend
                      ) << "] q=47.." << options.q_limit
                      << " primes=" << tail.prime_count
                      << " before/work/after="
                      << tail.before << '/' << tail.work_items
                      << '/' << tail.after
                      << " gpu/wall-ms="
                      << tail.gpu_ms << '/' << tail.wall_ms << '\n';
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options = parse_options(argc, argv);
        if (options.start < kMinimum || options.end <= options.start ||
            options.end > kMaximumExclusive) {
            throw std::invalid_argument(
                "range must satisfy 2^40 <= start < end < 2^62"
            );
        }
        if (options.window_tiles == 0 || options.window_tiles > 1024) {
            throw std::invalid_argument(
                "--window-tiles must be in 1..1024"
            );
        }
        if (options.exact && !options.tile_rows_explicit) {
            const u64 maximum_m = floor_sqrt_host(
                (4 * options.end - 2) / 27
            );
            options.tile_rows =
                (maximum_m + options.window_tiles - 1) /
                options.window_tiles;
        }
        if (options.tile_rows == 0 ||
            options.tile_rows > static_cast<u64>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("--tile-rows is out of range");
        }
        if (options.value_capacity == 0) {
            throw std::invalid_argument("--value-capacity must be positive");
        }
        if (
            options.value_capacity >
            std::numeric_limits<std::size_t>::max() / sizeof(u64)
        ) {
            throw std::invalid_argument(
                "--value-capacity is too large for device allocations"
            );
        }
        if (
            options.tail_backend == kTailBackendBand &&
            options.q_limit > kDefaultQLimit &&
            options.value_capacity >
                std::numeric_limits<std::uint32_t>::max()
        ) {
            throw std::invalid_argument(
                "band tail requires --value-capacity <= 2^32-1"
            );
        }
        if (options.repeats <= 0 || options.repeats > 1000) {
            throw std::invalid_argument("--repeats must be in 1..1000");
        }
        if (options.cpu_threads == 0) {
            throw std::invalid_argument("--cpu-threads must be positive");
        }
        if (options.cpu_chunk == 0 || options.cpu_chunk > 4096) {
            throw std::invalid_argument(
                "--cpu-chunk must be in 1..4096"
            );
        }
        if (
            options.q_limit < kDefaultQLimit ||
            options.q_limit > kMaximumQLimit
        ) {
            throw std::invalid_argument(
                "--q-limit must be in 43..10000"
            );
        }
        if (
            options.cpu_check &&
            (
                options.end - options.start > 1'000'000 ||
                options.end > 10'000'000'000'000'000ull ||
                options.mode != kModeFull
            )
        ) {
            throw std::invalid_argument(
                "--cpu-check requires --mode full, span <= 1000000, end <= 1e16"
            );
        }
        if (options.exact) {
            if (options.cpu_check) {
                throw std::invalid_argument(
                    "--exact and --cpu-check are separate modes"
                );
            }
            if (options.mode != kModeFull) {
                throw std::invalid_argument(
                    "--exact requires --mode full"
                );
            }
            if (
                options.backend == kBackendNone ||
                options.backend == kBackendBoth
            ) {
                throw std::invalid_argument(
                    "--exact requires --backend naive, work, or queue"
                );
            }
            if (options.repeats != 1) {
                throw std::invalid_argument(
                    "--exact requires --repeats 1"
                );
            }
            if (
                options.exact_backend != kExactBackendDirect &&
                options.tower_cache <= 2
            ) {
                throw std::invalid_argument(
                    "rough exact backend requires --tower-cache >= 3; "
                    "use --exact-backend direct for an uncached run"
                );
            }
            if (
                options.checkpoint_seconds != 0 &&
                options.checkpoint.empty()
            ) {
                throw std::invalid_argument(
                    "--checkpoint-seconds requires --checkpoint"
                );
            }
        } else {
            if (!options.checkpoint.empty()) {
                throw std::invalid_argument(
                    "--checkpoint requires --exact"
                );
            }
            if (options.exact_backend_explicit) {
                throw std::invalid_argument(
                    "--exact-backend requires --exact"
                );
            }
            if (
                options.p_window != 0 ||
                options.checkpoint_seconds != 0 ||
                options.progress_seconds != 0 ||
                options.stop_on_factor
            ) {
                throw std::invalid_argument(
                    "--p-window, --checkpoint-seconds, and "
                    "--progress-seconds/--stop-on-factor require --exact"
                );
            }
        }

        if (options.exact) {
            std::cout << "Building CPU tower cache..." << std::flush;
            const auto cache_begin = std::chrono::steady_clock::now();
            fast2power::initialize_tower_cache(options.tower_cache);
            const double cache_seconds =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - cache_begin
                ).count();
            std::cout << " done (" << std::fixed
                      << std::setprecision(2)
                      << cache_seconds << " s)\n" << std::flush;
        }

        cuda_check(cudaSetDevice(0), "cudaSetDevice");
        cudaDeviceProp properties{};
        cuda_check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        upload_component_tower_table(options.end);
        TailProjectionTable tail_table(options.end, options.q_limit);
        Workspace workspace(options.value_capacity);
        std::cout << "GPU: " << properties.name << " (sm_"
                  << properties.major << properties.minor << ", "
                  << properties.multiProcessorCount << " SMs)\n"
                  << "Range: [" << options.start << ", " << options.end << ")"
                  << ", span=" << options.end - options.start
                  << ", form=4p=L^2+27M^2"
                  << ", wheel=" << kFormWheel
                  << ", q-limit=" << options.q_limit
                  << ", tail-primes=" << tail_table.primes.size()
                  << ", tail-backend="
                  << tail_backend_name(options.tail_backend)
                  << ", tile-rows=" << options.tile_rows
                  << ", value-capacity=" << options.value_capacity;
        if (options.exact) {
            std::cout << ", mode=exact"
                      << ", exact-backend="
                      << exact_backend_name(options.exact_backend)
                      << ", deduplicate="
                      << (
                          options.deduplicate_exact ?
                              "on" : "off"
                      )
                      << ", cpu-threads=" << options.cpu_threads
                      << ", cpu-chunk=" << options.cpu_chunk
                      << ", tower-cache=" << options.tower_cache;
            if (options.p_window != 0) {
                std::cout
                    << ", p-window=" << options.p_window
                    << ", window-tiles=" << options.window_tiles
                    << ", checkpoint-seconds="
                    << options.checkpoint_seconds
                    << ", progress-seconds="
                    << options.progress_seconds;
            }
        }
        std::cout << '\n' << std::flush;

        if (options.exact) {
            const u64 global_maximum_m = floor_sqrt_host(
                (4 * options.end - 2) / 27
            );
            ExactCheckpoint resume = load_exact_checkpoint(
                options.checkpoint, options, global_maximum_m
            );
            if (options.p_window == 0) {
                std::cout
                    << "Exact checkpoint unit: next M row; rows [1,"
                    << global_maximum_m
                    << "] must all complete before the numeric interval is "
                       "exhausted.\n"
                    << "Starting at M=" << resume.next_m << ".\n"
                    << std::flush;
                if (resume.next_m > global_maximum_m) {
                    std::cout
                        << "Checkpoint already records all M rows complete; "
                           "the full numeric interval is exhausted.\n";
                    return 0;
                }
            } else {
                std::cout
                    << "Exact checkpoint unit: (p-window, next M row), "
                       "p-window=" << options.p_window
                    << ".\nStarting at p=" << resume.window_start
                    << ", M=" << resume.next_m << ".\n"
                    << std::flush;
                if (resume.window_start == options.end) {
                    std::cout
                        << "Checkpoint already records all p windows "
                           "complete; the full numeric interval is "
                           "exhausted.\n";
                    return 0;
                }
            }

            fast2power::GpuRoughFilterPtr rough_filter;
            fast2power::GpuEasyChainPtr easy_chain;
            if (options.exact_backend != kExactBackendDirect) {
                rough_filter = fast2power::make_gpu_rough_filter();
                easy_chain = fast2power::make_gpu_easy_chain();
            }
            ExactVerifier verifier(
                options.cpu_threads,
                options.q_limit,
                options.cpu_chunk
            );
            ExactBatchPipeline cpu_pipeline(verifier);
            ExactSearchStats exact_stats;
            bool cpu_batch_pending = false;
            bool stop_after_factor_requested = false;
            const int projection_blocks =
                properties.multiProcessorCount *
                kProjectionGridMultiplier;
            const auto exact_wall_begin =
                std::chrono::steady_clock::now();
            auto last_checkpoint_time = exact_wall_begin;
            auto last_progress_time = exact_wall_begin;
            ExactCheckpoint committed = resume;
            ExactCheckpoint durable = resume;
            u64 active_window_start = resume.window_start;
            u64 active_window_end =
                options.p_window == 0 ? options.end :
                resume.window_start + std::min(
                    options.p_window,
                    options.end - resume.window_start
                );
            u64 active_maximum_m = floor_sqrt_host(
                (4 * active_window_end - 2) / 27
            );
            const u64 session_rate_start =
                resume.next_m == 1 ?
                    resume.window_start :
                    active_window_end;
            const bool resumed =
                resume.window_start != options.start ||
                resume.next_m != 1;
            if (resumed) {
                std::cout
                    << "Resumed run: rates and counters below cover this "
                       "process only.  Interval rates conservatively exclude "
                       "a partially resumed first window; overall completion "
                       "still uses the durable global cursor.\n"
                    << std::flush;
            }
            ModeResult total_result;

            const auto commit_cpu_batch = [&](
                ExactPipelineResult completed
            ) {
                exact_stats.cpu_checked +=
                    completed.primary.checked_candidates;
                exact_stats.cpu_ms +=
                    completed.primary.milliseconds;
                if (completed.compared) {
                    exact_stats.comparison_checked +=
                        completed.direct_comparison.checked_candidates;
                    exact_stats.comparison_cpu_ms +=
                        completed.direct_comparison.milliseconds;
                }

                if (!completed.primary.factors.empty()) {
                    const std::filesystem::path factor_path =
                        "factors.txt";
                    {
                        std::ofstream factor_output(
                            factor_path, std::ios::app
                        );
                        if (!factor_output) {
                            throw std::runtime_error(
                                "cannot append factors.txt"
                            );
                        }
                        for (const u64 factor :
                             completed.primary.factors) {
                            std::cout << "\nFOUND FACTOR: "
                                      << factor << '\n';
                            factor_output << factor << '\n';
                            ++exact_stats.factors;
                        }
                        factor_output.flush();
                        if (!factor_output) {
                            throw std::runtime_error(
                                "cannot flush factors.txt"
                            );
                        }
                    }
                    // A factor must reach stable storage before the
                    // checkpoint is allowed to advance past its M rows.
                    sync_file_contents(factor_path);
                    sync_parent_directory(factor_path);
                }

                committed = {
                    completed.window_start,
                    completed.next_m
                };
                if (
                    options.p_window != 0 &&
                    completed.next_m > completed.maximum_m
                ) {
                    committed = {completed.window_end, 1};
                }

                const auto now = std::chrono::steady_clock::now();
                const bool factor_found =
                    !completed.primary.factors.empty();
                stop_after_factor_requested =
                    stop_after_factor_requested ||
                    (factor_found && options.stop_on_factor);
                bool checkpoint_due =
                    options.checkpoint_seconds == 0 ||
                    std::chrono::duration<double>(
                        now - last_checkpoint_time
                    ).count() >=
                        static_cast<double>(
                            options.checkpoint_seconds
                        );
                bool progress_due =
                    options.progress_seconds == 0 ||
                    std::chrono::duration<double>(
                        now - last_progress_time
                    ).count() >=
                        static_cast<double>(
                            options.progress_seconds
                        );
                checkpoint_due = checkpoint_due || factor_found;
                progress_due = progress_due || factor_found;
                if (checkpoint_due) {
                    save_exact_checkpoint(
                        options.checkpoint,
                        committed,
                        options
                    );
                    durable = committed;
                    last_checkpoint_time = now;
                }
                if (!progress_due) {
                    return;
                }

                const double m_progress = 100.0 *
                    static_cast<double>(
                        std::min(
                            completed.next_m - 1,
                            completed.maximum_m
                        )
                    ) /
                    static_cast<double>(completed.maximum_m);
                std::cout << "  exact ";
                if (options.p_window != 0) {
                    const ExactCheckpoint progress_cursor =
                        options.checkpoint.empty() ?
                            committed :
                            durable;
                    const double range_progress = 100.0 *
                        static_cast<double>(
                            progress_cursor.window_start -
                                options.start
                        ) /
                        static_cast<double>(
                            options.end - options.start
                        );
                    const double elapsed_seconds =
                        std::chrono::duration<double>(
                            now - exact_wall_begin
                        ).count();
                    const double completed_span =
                        static_cast<double>(
                            progress_cursor.window_start >
                                    session_rate_start ?
                                progress_cursor.window_start -
                                    session_rate_start :
                                0
                        );
                    const double rate =
                        elapsed_seconds == 0.0 ? 0.0 :
                        completed_span /
                            (elapsed_seconds * 1.0e9);
                    const double remaining_seconds =
                        rate == 0.0 ?
                            std::numeric_limits<double>::infinity() :
                            static_cast<double>(
                                options.end -
                                    progress_cursor.window_start
                            ) /
                            (rate * 1.0e9);
                    std::cout
                        << (
                            options.checkpoint.empty() ?
                                "p-completed=" :
                                "p-durable="
                        )
                        << progress_cursor.window_start
                        << " (" << std::fixed
                        << std::setprecision(4)
                        << range_progress << "%), active=["
                        << completed.window_start << ','
                        << completed.window_end << "), M-next="
                        << completed.next_m << " ("
                        << std::setprecision(2)
                        << m_progress << "%), rate="
                        << std::setprecision(3)
                        << rate << " Ginterval/s, ETA="
                        << std::setprecision(2)
                        << remaining_seconds / 3600.0 << " h, ";
                } else {
                    std::cout
                        << "M-next=" << completed.next_m
                        << " (" << std::fixed
                        << std::setprecision(2)
                        << m_progress << "%), ";
                }
                std::cout
                    << "raw/work/CPU="
                    << completed.raw_candidates << '/'
                    << completed.unique_candidates << '/'
                    << completed.primary.checked_candidates;
                if (
                    options.exact_backend !=
                    kExactBackendDirect
                ) {
                    std::cout << ", rough-fallback="
                              << completed.rough_fallbacks;
                }
                std::cout << ", CPU="
                          << completed.primary.milliseconds
                          << " ms";
                if (completed.compared) {
                    std::cout
                        << ", direct-compare="
                        << completed.direct_comparison
                               .checked_candidates
                        << '/'
                        << completed.direct_comparison
                               .milliseconds
                        << " ms PASS";
                }
                std::cout << ", factors="
                          << completed.primary.factors.size()
                          << '\n' << std::flush;
                last_progress_time = now;
            };

            const LeafCallback exact_leaf = [&](
                u64 m_begin,
                u64 row_count,
                const u64* device_values,
                u64 count
            ) {
                ++exact_stats.leaf_batches;
                exact_stats.gpu_candidates += count;
                auto candidates = copy_exact_survivors(
                    workspace,
                    tail_table,
                    device_values,
                    count,
                    projection_blocks,
                    exact_stats
                );
                if (options.deduplicate_exact) {
                    normalize_exact_survivors(
                        candidates, exact_stats
                    );
                }
                exact_stats.unique_candidates +=
                    candidates.size();

                ExactPipelineJob job;
                job.window_start = active_window_start;
                job.window_end = active_window_end;
                job.maximum_m = active_maximum_m;
                job.next_m = m_begin + row_count;
                job.raw_candidates = count;
                job.unique_candidates = candidates.size();
                if (
                    options.exact_backend ==
                    kExactBackendDirect
                ) {
                    job.rough_fallbacks = candidates.size();
                    job.primary = make_direct_exact_work(
                        candidates
                    );
                } else {
                    auto filtered =
                        fast2power::filter_gpu_rough(
                            *rough_filter, candidates
                        );
                    const auto& rough = filtered.stats;
                    const u64 rejected =
                        rough.rejected_cached +
                        rough.rejected_factored;
                    if (
                        rough.input_count != candidates.size() ||
                        rejected + filtered.fallbacks.size() !=
                            candidates.size()
                    ) {
                        throw std::runtime_error(
                            "rough filter count conservation failed"
                        );
                    }
                    merge_rough_stats(exact_stats, rough);
                    auto easy =
                        fast2power::filter_gpu_easy_chain(
                            *easy_chain, filtered.fallbacks
                        );
                    const auto& easy_stats = easy.stats;
                    if (
                        easy_stats.input_count !=
                            filtered.fallbacks.size() ||
                        easy_stats.rejected +
                                easy.fallbacks.size() !=
                            filtered.fallbacks.size() ||
                        easy_stats.eligible_count +
                                easy_stats.fallback_passthrough !=
                            easy_stats.input_count ||
                        easy_stats.rejected +
                                easy_stats.certified_pass +
                                easy_stats.fallback_invalid +
                                easy_stats.fallback_not_prime +
                                easy_stats.fallback_factor_failure +
                                easy_stats.fallback_capacity !=
                            easy_stats.eligible_count
                    ) {
                        throw std::runtime_error(
                            "easy-chain count conservation failed"
                        );
                    }
                    merge_easy_stats(exact_stats, easy_stats);
                    job.rough_fallbacks = easy.fallbacks.size();
                    job.primary = make_rough_exact_work(
                        easy.fallbacks
                    );
                    if (
                        options.exact_backend ==
                        kExactBackendCompare
                    ) {
                        job.compare = true;
                        job.direct_comparison =
                            make_direct_exact_work(candidates);
                    }
                }

                // CUDA has prepared this leaf while the persistent CPU pool
                // worked on the preceding one.  Commit that preceding leaf
                // before submitting the new CPU batch, preserving strictly
                // increasing checkpoint rows.
                if (cpu_batch_pending) {
                    commit_cpu_batch(cpu_pipeline.take());
                    cpu_batch_pending = false;
                    if (stop_after_factor_requested) {
                        throw StopAfterFactor{};
                    }
                }
                cpu_pipeline.submit(std::move(job));
                cpu_batch_pending = true;
            };

            u64 window_start = resume.window_start;
            u64 first_m = resume.next_m;
            try {
                while (window_start < options.end) {
                    const u64 remaining = options.end - window_start;
                    const u64 window_end =
                        options.p_window == 0 ?
                            options.end :
                            window_start +
                                std::min(options.p_window, remaining);
                    active_window_start = window_start;
                    active_window_end = window_end;
                    active_maximum_m = floor_sqrt_host(
                        (4 * window_end - 2) / 27
                    );

                    Options active_options = options;
                    active_options.start = window_start;
                    active_options.end = window_end;
                    if (!options.tile_rows_explicit) {
                        active_options.tile_rows =
                            (
                                active_maximum_m +
                                options.window_tiles - 1
                            ) /
                            options.window_tiles;
                    }
                    const ModeResult window_result = run_mode(
                        workspace,
                        active_options,
                        kModeFull,
                        options.backend,
                        options.tail_backend,
                        tail_table,
                        properties.multiProcessorCount,
                        first_m,
                        exact_leaf
                    );
                    merge_result(total_result, window_result);
                    window_start = window_end;
                    first_m = 1;
                }
            } catch (const StopAfterFactor&) {
                std::cout
                    << "Factor output is durable; "
                       "--stop-on-factor requested a successful exit.\n"
                    << std::flush;
                return 0;
            }
            if (cpu_batch_pending) {
                commit_cpu_batch(cpu_pipeline.take());
                cpu_batch_pending = false;
                if (stop_after_factor_requested) {
                    std::cout
                        << "Factor output is durable; "
                           "--stop-on-factor requested a successful exit.\n"
                        << std::flush;
                    return 0;
                }
            }
            const double exact_wall_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    exact_wall_begin
                ).count();
            const ExactCheckpoint finished =
                options.p_window == 0 ?
                    ExactCheckpoint{
                        options.start,
                        global_maximum_m + 1
                    } :
                    ExactCheckpoint{options.end, 1};
            save_exact_checkpoint(
                options.checkpoint, finished, options
            );
            durable = finished;
            total_result.wall_ms = exact_wall_ms;
            Options summary_options = options;
            summary_options.start = session_rate_start;
            print_result(
                summary_options,
                kModeFull,
                options.backend,
                1,
                total_result
            );
            std::cout
                << "Exact completion: ";
            if (options.p_window == 0) {
                std::cout
                    << "all M rows through " << global_maximum_m
                    << " finished";
            } else {
                std::cout
                    << "all p windows through " << options.end
                    << " finished";
            }
            std::cout
                << "; therefore the full numeric interval is exhausted. "
                   "leaves="
                << exact_stats.leaf_batches
                << ", GPU survivors=" << exact_stats.gpu_candidates
                << ", exact work=" << exact_stats.unique_candidates
                << ", CPU exact checked="
                << exact_stats.cpu_checked
                << ", factors=" << exact_stats.factors
                << (
                    resumed ?
                        ", conservative-session-end-to-end=" :
                        ", end-to-end="
                )
                << std::fixed << std::setprecision(3)
                << (
                    static_cast<double>(
                        options.end - session_rate_start
                    ) /
                    (exact_wall_ms * 1.0e6)
                )
                << " Ginterval/s (" << exact_wall_ms << " ms)"
                << ", strip/transfer/sort/CPU-ms="
                << std::fixed << std::setprecision(2)
                << exact_stats.strip_ms << '/'
                << exact_stats.transfer_ms << '/'
                << exact_stats.normalize_ms << '/'
                << exact_stats.cpu_ms << '\n';
            if (options.exact_backend != kExactBackendDirect) {
                std::cout
                    << "  rough reject(cache/factored)="
                    << exact_stats.rough_rejected_cached << '/'
                    << exact_stats.rough_rejected_factored
                    << ", fallback(invalid/cache-pass/base2/"
                       "rho-fail/factored-pass)="
                    << exact_stats.rough_fallback_invalid << '/'
                    << exact_stats.rough_fallback_cached_pass << '/'
                    << exact_stats.rough_fallback_base_two_pass << '/'
                    << exact_stats.rough_fallback_rho_failure << '/'
                    << exact_stats.rough_fallback_factored_pass
                    << ", gpu/wall-ms="
                    << exact_stats.rough_gpu_ms << '/'
                    << exact_stats.rough_wall_ms << '\n';
                std::cout
                    << "  easy-chain input/eligible/reject/CPU="
                    << exact_stats.easy_input << '/'
                    << exact_stats.easy_eligible << '/'
                    << exact_stats.easy_rejected << '/'
                    << exact_stats.cpu_checked
                    << ", keep(pass/passthrough/invalid/not-prime/"
                       "factor-fail/capacity)="
                    << exact_stats.easy_certified_pass << '/'
                    << exact_stats.easy_fallback_passthrough << '/'
                    << exact_stats.easy_fallback_invalid << '/'
                    << exact_stats.easy_fallback_not_prime << '/'
                    << exact_stats.easy_fallback_factor_failure << '/'
                    << exact_stats.easy_fallback_capacity
                    << ", rho-calls=" << exact_stats.easy_rho_calls
                    << ", gpu/wall-ms="
                    << exact_stats.easy_gpu_ms << '/'
                    << exact_stats.easy_wall_ms << '\n';
            }
            if (options.exact_backend == kExactBackendCompare) {
                std::cout
                    << "  direct-vs-filtered exact set: PASS"
                    << ", direct checked="
                    << exact_stats.comparison_checked
                    << ", direct CPU-ms="
                    << exact_stats.comparison_cpu_ms << '\n';
            }
            return 0;
        }

        for (int repeat = 1; repeat <= options.repeats; ++repeat) {
            const auto execute_backend = [&](int maximum_v2, int backend) {
                const ModeResult result = run_mode(
                    workspace,
                    options,
                    maximum_v2,
                    backend,
                    options.tail_backend,
                    tail_table,
                    properties.multiProcessorCount,
                    1,
                    LeafCallback{}
                );
                print_result(
                    options, maximum_v2, backend, repeat, result
                );
                if (options.cpu_check) {
                    validate_against_cpu_projection(
                        options, backend, tail_table, result
                    );
                }
            };
            const auto execute_mode = [&](int maximum_v2) {
                if (options.backend == kBackendBoth) {
                    execute_backend(maximum_v2, kBackendNaive);
                    execute_backend(maximum_v2, kBackendWork);
                } else {
                    execute_backend(maximum_v2, options.backend);
                }
            };
            if (options.mode == kModeBoth) {
                execute_mode(2);
                execute_mode(3);
            } else {
                execute_mode(options.mode);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
