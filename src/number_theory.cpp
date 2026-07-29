#include "fast2power.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#include <limits>
#include <numeric>
#include <stdexcept>

namespace fast2power {
namespace {

std::vector<std::uint32_t> g_tower_cache;

struct PrimePower {
    u64 prime = 0;
    int exponent = 0;
};

struct Factorization {
    std::array<PrimePower, 16> values{};
    int count = 0;

    void add(u64 prime) {
        for (int i = 0; i < count; ++i) {
            if (values[i].prime == prime) {
                ++values[i].exponent;
                return;
            }
        }
        if (count >= static_cast<int>(values.size())) {
            throw std::runtime_error("too many distinct prime factors");
        }
        values[count++] = {prime, 1};
    }

    auto begin() const { return values.begin(); }
    auto end() const { return values.begin() + count; }
};

const std::uint16_t kFj64Bases[] = {
#include "fast2power/internal/fj64.inc"
};

u64 high_product(u64 a, u64 b) {
#if defined(_MSC_VER) && defined(_M_X64)
    u64 high = 0;
    (void)_umul128(a, b, &high);
    return high;
#else
    return static_cast<u64>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

u64 multiply_mod(u64 a, u64 b, u64 modulus) {
#if defined(_MSC_VER) && defined(_M_X64)
    u64 high = 0;
    const u64 low = _umul128(a, b, &high);
    u64 remainder = 0;
    (void)_udiv128(high, low, modulus, &remainder);
    return remainder;
#else
    return static_cast<u64>((static_cast<unsigned __int128>(a) * b) % modulus);
#endif
}

struct HostMontgomery {
    u64 modulus;
    u64 inverse = 1;
    u64 one;
    u64 r_squared;

    explicit HostMontgomery(u64 value) : modulus(value), one(0), r_squared(0) {
        for (int i = 0; i < 6; ++i) {
            inverse *= 2 - modulus * inverse;
        }

        r_squared = (u64(1) << 63) % modulus;
        one = add(r_squared, r_squared);
        r_squared = add(one, one);
        for (int i = 0; i < 6; ++i) {
            r_squared = multiply(r_squared, r_squared);
        }
    }

    u64 add(u64 left, u64 right) const {
        const u64 result = left + right;
        return (result >= modulus || result < left) ? result - modulus : result;
    }

    u64 sub(u64 left, u64 right) const {
        u64 result = left - right;
        if (result > left) {
            result += modulus;
        }
        return result;
    }

    u64 reduce(u64 low, u64 high) const {
        const u64 quotient = low * inverse;
        const u64 multiple_high = high_product(quotient, modulus);
        return sub(high, multiple_high);
    }

    u64 multiply(u64 left, u64 right) const {
#if defined(_MSC_VER) && defined(_M_X64)
        u64 high = 0;
        const u64 low = _umul128(left, right, &high);
        return reduce(low, high);
#else
        const auto product = static_cast<unsigned __int128>(left) * right;
        return reduce(static_cast<u64>(product), static_cast<u64>(product >> 64));
#endif
    }

    u64 transform(u64 value) const {
        return multiply(value % modulus, r_squared);
    }

    u64 power_transformed(u64 base, u64 exponent) const {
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

    u64 power_montgomery(u64 base, u64 exponent) const {
        return power_transformed(transform(base), exponent);
    }

    u64 power(u64 base, u64 exponent) const {
        return reduce(power_montgomery(base, exponent), 0);
    }
};

u64 gcd_u64(u64 a, u64 b) {
    while (b != 0) {
        const u64 next = a % b;
        a = b;
        b = next;
    }
    return a;
}

bool strong_probable_prime(
    u64 n,
    u64 raw_base
) {
    u64 odd_part = n - 1;
    const int twos = std::countr_zero(odd_part);
    odd_part >>= twos;
    const u64 base = raw_base % n;
    if (base == 0) {
        return true;
    }
    const HostMontgomery montgomery(n);
    u64 value = montgomery.power_montgomery(base, odd_part);
    const u64 minus_one = montgomery.sub(0, montgomery.one);
    if (value == montgomery.one || value == minus_one) {
        return true;
    }
    for (int i = 1; i < twos; ++i) {
        value = montgomery.multiply(value, value);
        if (value == minus_one) {
            return true;
        }
        if (value == montgomery.one) {
            return false;
        }
    }
    return false;
}

u64 pollard_rho(u64 n) {
    if ((n & 1) == 0) {
        return 2;
    }
    if (n % 3 == 0) {
        return 3;
    }

    for (u64 c = 1; ; ++c) {
        const HostMontgomery montgomery(n);
        const u64 increment = montgomery.transform(c);
        u64 y = montgomery.transform(2);
        u64 r = 1;
        u64 q = montgomery.one;
        constexpr u64 block = 128;
        u64 g = 1;
        u64 x = 0;
        u64 ys = 0;

        while (g == 1) {
            x = y;
            for (u64 i = 0; i < r; ++i) {
                y = montgomery.add(montgomery.multiply(y, y), increment);
            }
            for (u64 k = 0; k < r && g == 1; k += block) {
                ys = y;
                const u64 limit = std::min(block, r - k);
                for (u64 i = 0; i < limit; ++i) {
                    y = montgomery.add(montgomery.multiply(y, y), increment);
                    q = montgomery.multiply(q, montgomery.sub(x, y));
                }
                g = gcd_u64(montgomery.reduce(q, 0), n);
            }
            r <<= 1;
        }

        if (g == n) {
            do {
                ys = montgomery.add(montgomery.multiply(ys, ys), increment);
                g = gcd_u64(montgomery.reduce(montgomery.sub(x, ys), 0), n);
            } while (g == 1);
        }
        if (g != n) {
            return g;
        }
    }
}

const std::vector<std::uint32_t>& trial_primes();

void factor_rec(
    u64 n,
    Factorization& factors
) {
    if (n == 1) {
        return;
    }
    // Avoid sending obvious small factors through Miller--Rabin and
    // Pollard--Rho.  This matters especially for p-1, which is deliberately
    // rich in the same small factors used by the projection sieve.
    for (const u64 prime : trial_primes()) {
        if (prime > 997) {
            break;
        }
        if (prime * prime > n) {
            factors.add(n);
            return;
        }
        if (n % prime == 0) {
            do {
                factors.add(prime);
                n /= prime;
            } while (n % prime == 0);
            if (n == 1) {
                return;
            }
        }
    }
    if (n == 1) {
        return;
    }
    if (is_prime(n)) {
        factors.add(n);
        return;
    }
    const u64 factor = pollard_rho(n);
    factor_rec(factor, factors);
    factor_rec(n / factor, factors);
}

u64 carmichael_odd_hint(u64 n, u64 factor_hint) {
    Factorization factors;
    if (
        factor_hint > 1 &&
        factor_hint < n &&
        n % factor_hint == 0
    ) {
        const u64 other = n / factor_hint;
        factor_rec(std::min(factor_hint, other), factors);
        factor_rec(std::max(factor_hint, other), factors);
    } else {
        factor_rec(n, factors);
    }
    u64 lambda = 1;
    for (const auto& [prime, exponent] : factors) {
        u64 component = prime - 1;
        for (int i = 1; i < exponent; ++i) {
            component *= prime;
        }
        const u64 divisor = std::gcd(lambda, component);
        lambda = (lambda / divisor) * component;
    }
    return lambda;
}

const std::vector<std::uint32_t>& trial_primes() {
    static const std::vector<std::uint32_t> primes = [] {
        constexpr std::uint32_t limit = 100'000;
        std::vector<bool> composite(limit + 1, false);
        std::vector<std::uint32_t> result;
        for (std::uint32_t value = 2; value <= limit; ++value) {
            if (composite[value]) {
                continue;
            }
            result.push_back(value);
            if (u64(value) * value <= limit) {
                for (std::uint32_t multiple = value * value; multiple <= limit; multiple += value) {
                    composite[multiple] = true;
                }
            }
        }
        return result;
    }();
    return primes;
}

bool factor_easily(u64 n, std::uint32_t bound, Factorization& factors) {
    for (const std::uint32_t prime : trial_primes()) {
        if (prime > bound || u64(prime) * prime > n) {
            break;
        }
        if (n % prime != 0) {
            continue;
        }
        do {
            factors.add(prime);
            n /= prime;
        } while (n % prime == 0);
    }
    if (n == 1) {
        return true;
    }
    if (!is_prime(n)) {
        return false;
    }
    factors.add(n);
    return true;
}

bool easy_tower_mod_impl(u64 modulus, std::uint32_t bound, u64& result) {
    if (modulus <= 2) {
        result = 0;
        return true;
    }
    const int twos = std::countr_zero(modulus);
    const u64 odd = modulus >> twos;
    result = 0;
    if (odd != 1) {
        if ((odd >> 1) < g_tower_cache.size()) {
            result = g_tower_cache[odd >> 1];
        } else {
            Factorization factors;
            if (!factor_easily(odd, bound, factors)) {
                return false;
            }
            u64 lambda = 1;
            for (const auto& [prime, exponent] : factors) {
                u64 component = prime - 1;
                for (int i = 1; i < exponent; ++i) {
                    component *= prime;
                }
                lambda = std::lcm(lambda, component);
            }
            u64 exponent = 0;
            if (!easy_tower_mod_impl(lambda, bound, exponent)) {
                return false;
            }
            result = pow_mod(2, exponent, odd);
        }
    }
    for (int bit = 0; bit < twos; ++bit) {
        result += odd * (result & (u64(1) << bit));
    }
    return true;
}

u64 tower_mod_impl(u64 modulus, u64 factor_hint) {
    if (modulus <= 2) {
        return 0;
    }

    const int power_of_two = std::countr_zero(modulus);
    const u64 odd = modulus >> power_of_two;
    u64 result = 0;
    if (odd != 1) {
        if ((odd >> 1) < g_tower_cache.size()) {
            result = g_tower_cache[odd >> 1];
        } else {
            const u64 lambda =
                carmichael_odd_hint(odd, factor_hint);
            const u64 exponent = tower_mod_impl(lambda, 0);
            result = pow_mod(2, exponent, odd);
        }
    }

    // CRT lift: result mod odd, zero mod 2^power_of_two.
    for (int bit = 0; bit < power_of_two; ++bit) {
        result += odd * (result & (u64(1) << bit));
    }
    return result;
}

u64 pow_mod_small(u64 base, u64 exponent, std::uint32_t modulus) {
    u64 result = 1 % modulus;
    base %= modulus;
    while (exponent != 0) {
        if ((exponent & 1) != 0) {
            result = (result * base) % modulus;
        }
        exponent >>= 1;
        if (exponent != 0) {
            base = (base * base) % modulus;
        }
    }
    return result;
}

} // namespace

u64 pow_mod(u64 base, u64 exponent, u64 modulus) {
    if (modulus == 1) {
        return 0;
    }
    if ((modulus & 1) != 0 && exponent >= 16) {
        return HostMontgomery(modulus).power(base, exponent);
    }
    u64 result = 1 % modulus;
    base %= modulus;
    while (exponent != 0) {
        if ((exponent & 1) != 0) {
            result = multiply_mod(result, base, modulus);
        }
        exponent >>= 1;
        if (exponent != 0) {
            base = multiply_mod(base, base, modulus);
        }
    }
    return result;
}

bool is_prime(u64 n) {
    if (n < 2) {
        return false;
    }
    for (const u64 small : {2ull, 3ull, 5ull, 7ull, 11ull, 13ull, 17ull, 19ull, 23ull, 29ull, 31ull, 37ull}) {
        if (n % small == 0) {
            return n == small;
        }
    }

    if (n <= 0xffffffffull) {
        // Deterministic throughout the 32-bit range.
        for (const u64 base : {2ull, 3ull, 5ull, 7ull, 11ull}) {
            if (!strong_probable_prime(n, base)) {
                return false;
            }
        }
        return true;
    }

    // Forisek--Jancina: base 2 plus one hashed base is deterministic for
    // unsigned 64-bit inputs.  This replaces seven generic Miller--Rabin
    // rounds in the factorisation hot path.
    if (!strong_probable_prime(n, 2)) {
        return false;
    }
    u64 hash = n;
    hash = ((hash >> 32) ^ hash) * 0x45d9f3b3335b369ull;
    hash = ((hash >> 32) ^ hash) * 0x3335b36945d9f3bull;
    hash = ((hash >> 32) ^ hash) & 262143;
    return strong_probable_prime(n, kFj64Bases[hash]);
}

// The caller has already established that n passes a strong base-2 test.
// Together with the remaining bases below this is the same deterministic
// 64-bit test as is_prime(), without repeating the comparatively expensive
// base-2 modular exponentiation.
static bool is_prime_after_known_base_two(u64 n) {
    if (n < 2) {
        return false;
    }
    for (const u64 small : {
             2ull, 3ull, 5ull, 7ull, 11ull, 13ull,
             17ull, 19ull, 23ull, 29ull, 31ull, 37ull
         }) {
        if (n % small == 0) {
            return n == small;
        }
    }
    if (n <= 0xffffffffull) {
        for (const u64 base : {3ull, 5ull, 7ull, 11ull}) {
            if (!strong_probable_prime(n, base)) {
                return false;
            }
        }
        return true;
    }
    u64 hash = n;
    hash = ((hash >> 32) ^ hash) * 0x45d9f3b3335b369ull;
    hash = ((hash >> 32) ^ hash) * 0x3335b36945d9f3bull;
    hash = ((hash >> 32) ^ hash) & 262143;
    return strong_probable_prime(n, kFj64Bases[hash]);
}

void initialize_tower_cache(std::uint32_t limit) {
    if (limit <= 2) {
        g_tower_cache.clear();
        return;
    }
    if ((limit & 1) != 0) {
        if (limit == std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument(
                "tower cache limit is too large to round up"
            );
        }
        ++limit;
    }

    const std::size_t entries = limit >> 1;
    std::vector<std::uint32_t> smallest_factor(entries, 0);
    const auto root = static_cast<std::uint32_t>(std::sqrt(static_cast<double>(limit))) + 1;
    for (std::uint32_t prime = 3; prime <= root; prime += 2) {
        if (smallest_factor[prime >> 1] != 0) {
            continue;
        }
        for (u64 multiple = u64(prime) * prime; multiple < limit; multiple += 2ull * prime) {
            auto& factor = smallest_factor[multiple >> 1];
            if (factor == 0) {
                factor = prime;
            }
        }
    }

    g_tower_cache.assign(entries, 0);
    for (std::uint32_t odd = 3; odd < limit; odd += 2) {
        std::uint32_t remaining = odd;
        u64 phi = odd;
        while (remaining > 1) {
            std::uint32_t prime = smallest_factor[remaining >> 1];
            if (prime == 0) {
                prime = remaining;
            }
            phi -= phi / prime;
            do {
                remaining /= prime;
            } while (remaining % prime == 0);
        }

        const int twos = std::countr_zero(phi);
        const u64 phi_odd = phi >> twos;
        u64 exponent = 0;
        if (phi_odd != 1) {
            exponent = g_tower_cache[phi_odd >> 1];
        }
        for (int bit = 0; bit < twos; ++bit) {
            exponent += phi_odd * (exponent & (u64(1) << bit));
        }
        g_tower_cache[odd >> 1] = static_cast<std::uint32_t>(
            pow_mod_small(2, exponent, odd)
        );
    }
}

const std::uint32_t* tower_cache_data() {
    return g_tower_cache.data();
}

std::size_t tower_cache_size() {
    return g_tower_cache.size();
}

u64 tower_mod(u64 modulus) {
    return tower_mod_impl(modulus, 0);
}

u64 tower_mod_hint(u64 modulus, u64 factor_hint) {
    return tower_mod_impl(modulus, factor_hint);
}

bool matches_tower_congruence(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor
) {
    if (p <= 3) {
        return false;
    }

    // Factor the odd part once and use every component covered by the global
    // cache as a cheap character projection.  A medium-size factor of p-1
    // almost always rejects the candidate before the full Carmichael chain.
    Factorization factors;
    const u64 cofactor = unfactored_cofactor != 0
        ? unfactored_cofactor
        : (p - 1) >> std::countr_zero(p - 1);
    factor_rec(cofactor, factors);
    struct Component {
        u64 prime;
        u64 power;
        bool cached;
    };
    std::vector<Component> components;
    for (const auto& [prime, exponent] : factors) {
        bool covered_by_gpu = false;
        if (prime == 3 && exponent == 1) {
            covered_by_gpu = true;
        } else if (prime > kProjectionPrimes.back() && prime <= gpu_tail_prime_limit) {
            covered_by_gpu = true;
        } else {
            const auto found = std::find(kProjectionPrimes.begin(), kProjectionPrimes.end(), prime);
            if (found != kProjectionPrimes.end()) {
                const int index = static_cast<int>(found - kProjectionPrimes.begin());
                covered_by_gpu = index < gpu_projection_count;
            }
        }
        if (covered_by_gpu) {
            continue;
        }
        u64 component = 1;
        for (int i = 0; i < exponent; ++i) {
            component *= prime;
        }
        components.push_back({prime, component, (component >> 1) < g_tower_cache.size()});
    }
    std::sort(components.begin(), components.end(), [](const Component& left, const Component& right) {
        if (left.cached != right.cached) {
            return left.cached;
        }
        return left.power > right.power;
    });

    const HostMontgomery p_montgomery(p);
    const u64 target = p_montgomery.transform(p - 3);
    const u64 inverse_two = (p_montgomery.one & 1) == 0
        ? p_montgomery.one >> 1
        : (p_montgomery.one + p) >> 1;
    for (const auto& component : components) {
        u64 tower_residue = 0;
        if (component.cached) {
            tower_residue = g_tower_cache[component.power >> 1];
        } else {
            // lambda(q^a) = q^(a-1) * (q-1), and q is already known prime
            // from the factorisation of p-1.
            const u64 lambda = (component.power / component.prime) * (component.prime - 1);
            tower_residue = pow_mod(2, tower_mod(lambda), component.power);
        }
        const u64 inverse_power = p_montgomery.power_transformed(inverse_two, tower_residue);
        const u64 base = p_montgomery.multiply(target, inverse_power);
        if (p_montgomery.power_transformed(base, (p - 1) / component.power) != p_montgomery.one) {
            return false;
        }
    }

    // The base CUDA projection covers the full 2-primary component and one
    // factor of 3.  The loop covers every remaining prime-power component.
    // For prime p their intersection has order one, hence is the exact
    // congruence.  is_exact_factor checks primality immediately afterwards.
    return true;
}

bool is_exact_factor(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor
) {
    // Congruence failure is overwhelmingly more common and does not require p
    // to be prime.  Keep primality last, as in Goucher's original search.
    return matches_tower_congruence(
        p, gpu_projection_count, gpu_tail_prime_limit, unfactored_cofactor
    ) && is_prime(p);
}

bool matches_tower_congruence_incremental_hint(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor,
    u64 factor_hint,
    bool cofactor_passed_base_two
) {
    if (p <= 3) {
        return false;
    }

    const auto covered_by_gpu = [&](u64 prime, int exponent) {
        if (prime == 3 && exponent == 1) {
            return true;
        }
        if (prime > kProjectionPrimes.back() &&
            prime <= gpu_tail_prime_limit) {
            return true;
        }
        const auto found = std::find(
            kProjectionPrimes.begin(), kProjectionPrimes.end(), prime
        );
        return found != kProjectionPrimes.end() &&
            static_cast<int>(found - kProjectionPrimes.begin()) <
                gpu_projection_count;
    };

    const HostMontgomery p_montgomery(p);
    const u64 target = p_montgomery.transform(p - 3);
    const u64 inverse_two = (p_montgomery.one & 1) == 0
        ? p_montgomery.one >> 1
        : (p_montgomery.one + p) >> 1;

    const auto project_component = [&](u64 prime, u64 component) {
        u64 tower_residue = 0;
        if ((component >> 1) < g_tower_cache.size()) {
            tower_residue = g_tower_cache[component >> 1];
        } else {
            const u64 lambda =
                (component / prime) * (prime - 1);
            tower_residue = pow_mod(
                2, tower_mod(lambda), component
            );
        }
        const u64 inverse_power =
            p_montgomery.power_transformed(inverse_two, tower_residue);
        const u64 base =
            p_montgomery.multiply(target, inverse_power);
        return p_montgomery.power_transformed(
            base, (p - 1) / component
        ) == p_montgomery.one;
    };

    Factorization factors;
    const bool gpu_cofactor_skips_trial_division =
        unfactored_cofactor != 0 &&
        gpu_projection_count >= static_cast<int>(kProjectionPrimes.size()) &&
        gpu_tail_prime_limit >= 997;
    const auto visit_prime = [&](u64 prime) {
        int previous_exponent = 0;
        for (int index = 0; index < factors.count; ++index) {
            if (factors.values[index].prime == prime) {
                previous_exponent = factors.values[index].exponent;
                break;
            }
        }
        factors.add(prime);
        // A prime-power projection implies its prime projection.  Test the
        // prime as soon as it is discovered so a failure can avoid factoring
        // the other Pollard--Rho branch.  Repeated copies are combined below.
        return previous_exponent != 0 ||
            covered_by_gpu(prime, 1) ||
            project_component(prime, prime);
    };

    const auto factor_and_project = [&](
        auto&& self,
        u64 value,
        bool value_passed_base_two
    ) -> bool {
        if (value == 1) {
            return true;
        }
        bool known_base_two = value_passed_base_two;
        if (gpu_cofactor_skips_trial_division) {
            // The CUDA cofactor has already had every prime from 5 through
            // the tail limit divided out.  Only 3 remains because the base
            // projection covers one 3-component without stripping its higher
            // powers.  Avoid walking the whole <=997 prime table per survivor.
            while (value % 3 == 0) {
                if (!visit_prime(3)) {
                    return false;
                }
                value /= 3;
                known_base_two = false;
            }
            if (value == 1) {
                return true;
            }
        } else {
            for (const u64 prime : trial_primes()) {
                if (prime > 997 || prime * prime > value) {
                    break;
                }
                // A nonzero GPU cofactor has already had every fixed/tail
                // projection prime divided out.  The base stage is the
                // exception: it covers one factor of 3 but deliberately
                // leaves the full 3-primary part in the cofactor.
                if (unfactored_cofactor != 0 && prime != 3 &&
                    covered_by_gpu(prime, 1)) {
                    continue;
                }
                if (value % prime != 0) {
                    continue;
                }
                do {
                    if (!visit_prime(prime)) {
                        return false;
                    }
                    value /= prime;
                    known_base_two = false;
                } while (value % prime == 0);
                if (value == 1) {
                    return true;
                }
            }
        }
        if (
            known_base_two
                ? is_prime_after_known_base_two(value)
                : is_prime(value)
        ) {
            return visit_prime(value);
        }
        const u64 divisor = pollard_rho(value);
        const u64 other = value / divisor;
        const u64 first = std::min(divisor, other);
        const u64 second = std::max(divisor, other);
        return self(self, first, false) &&
            self(self, second, false);
    };

    const u64 cofactor = unfactored_cofactor != 0
        ? unfactored_cofactor
        : (p - 1) >> std::countr_zero(p - 1);
    const bool valid_hint =
        factor_hint > 1 &&
        factor_hint < cofactor &&
        cofactor % factor_hint == 0;
    if (valid_hint) {
        const u64 other = cofactor / factor_hint;
        const u64 first = std::min(factor_hint, other);
        const u64 second = std::max(factor_hint, other);
        if (
            !factor_and_project(factor_and_project, first, false) ||
            !factor_and_project(factor_and_project, second, false)
        ) {
            return false;
        }
    } else if (!factor_and_project(
                   factor_and_project,
                   cofactor,
                   cofactor_passed_base_two
               )) {
        return false;
    }

    // If q occurs more than once, the early q test was necessary but not
    // sufficient.  Finish with the full q^e component.
    for (const auto& [prime, exponent] : factors) {
        if (exponent == 1 || covered_by_gpu(prime, exponent)) {
            continue;
        }
        u64 component = 1;
        for (int index = 0; index < exponent; ++index) {
            component *= prime;
        }
        if (!project_component(prime, component)) {
            return false;
        }
    }
    return true;
}

bool matches_tower_congruence_incremental(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor
) {
    return matches_tower_congruence_incremental_hint(
        p,
        gpu_projection_count,
        gpu_tail_prime_limit,
        unfactored_cofactor,
        0,
        false
    );
}

bool is_exact_factor_incremental(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor
) {
    return matches_tower_congruence_incremental(
        p,
        gpu_projection_count,
        gpu_tail_prime_limit,
        unfactored_cofactor
    ) && is_prime(p);
}

bool is_exact_factor_incremental_hint(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    u64 unfactored_cofactor,
    u64 factor_hint,
    bool cofactor_passed_base_two
) {
    return matches_tower_congruence_incremental_hint(
        p,
        gpu_projection_count,
        gpu_tail_prime_limit,
        unfactored_cofactor,
        factor_hint,
        cofactor_passed_base_two
    ) && is_prime(p);
}

EasyCheckResult check_easy_factor(
    u64 p,
    int gpu_projection_count,
    std::uint32_t gpu_tail_prime_limit,
    std::uint32_t trial_bound,
    u64 unfactored_cofactor
) {
    if (p <= 3) {
        return EasyCheckResult::rejected;
    }

    Factorization factors;
    const u64 odd_part = unfactored_cofactor != 0
        ? unfactored_cofactor
        : (p - 1) >> std::countr_zero(p - 1);
    if (!factor_easily(odd_part, trial_bound, factors)) {
        return EasyCheckResult::skipped;
    }

    struct Component {
        u64 prime;
        u64 power;
        bool cached;
    };
    std::vector<Component> components;
    for (const auto& [prime, exponent] : factors) {
        bool covered_by_gpu = prime == 3 && exponent == 1;
        if (!covered_by_gpu && prime > kProjectionPrimes.back() && prime <= gpu_tail_prime_limit) {
            covered_by_gpu = true;
        }
        if (!covered_by_gpu) {
            const auto found = std::find(kProjectionPrimes.begin(), kProjectionPrimes.end(), prime);
            if (found != kProjectionPrimes.end()) {
                covered_by_gpu = static_cast<int>(found - kProjectionPrimes.begin()) < gpu_projection_count;
            }
        }
        if (covered_by_gpu) {
            continue;
        }
        u64 power = 1;
        for (int i = 0; i < exponent; ++i) {
            power *= prime;
        }
        components.push_back({prime, power, (power >> 1) < g_tower_cache.size()});
    }
    std::sort(components.begin(), components.end(), [](const Component& left, const Component& right) {
        if (left.cached != right.cached) {
            return left.cached;
        }
        return left.power > right.power;
    });

    const HostMontgomery p_montgomery(p);
    const u64 target = p_montgomery.transform(p - 3);
    const u64 inverse_two = (p_montgomery.one & 1) == 0
        ? p_montgomery.one >> 1
        : (p_montgomery.one + p) >> 1;
    for (const auto& component : components) {
        u64 tower_residue = 0;
        if (component.cached) {
            tower_residue = g_tower_cache[component.power >> 1];
        } else if (!easy_tower_mod_impl(component.power, trial_bound, tower_residue)) {
            return EasyCheckResult::skipped;
        }
        const u64 inverse_power = p_montgomery.power_transformed(inverse_two, tower_residue);
        const u64 base = p_montgomery.multiply(target, inverse_power);
        if (p_montgomery.power_transformed(base, (p - 1) / component.power) != p_montgomery.one) {
            return EasyCheckResult::rejected;
        }
    }

    return is_prime(p) ? EasyCheckResult::factor : EasyCheckResult::rejected;
}

std::vector<std::uint32_t> make_wheel_residues() {
    std::vector<std::uint32_t> residues;
    residues.reserve(900'000);
    for (u64 value = 1; value < kWheel; value += 6) {
        if (value % 5 != 0 && value % 7 != 0 && value % 11 != 0 &&
            value % 13 != 0 && value % 17 != 0 && value % 19 != 0) {
            residues.push_back(static_cast<std::uint32_t>(value));
        }
    }
    return residues;
}

u64 count_wheel_candidates(u64 start, u64 end, const std::vector<std::uint32_t>& residues) {
    if (end <= start) {
        return 0;
    }
    const auto before = [&](u64 limit) -> u64 {
        const u64 cycles = limit / kWheel;
        const auto remainder = static_cast<std::uint32_t>(limit % kWheel);
        const u64 partial = static_cast<u64>(
            std::lower_bound(residues.begin(), residues.end(), remainder) - residues.begin()
        );
        return cycles * residues.size() + partial;
    };
    return before(end) - before(start);
}

ProjectionTable make_projection_table(u64 end, std::uint32_t tail_prime_limit) {
    ProjectionTable table;
    table.tail_primes.reserve(kMaxTailProjectionPrimes);
    table.tail_tower_mod.reserve(kMaxTailProjectionPrimes);
    u64 three_power = 1;
    while (
        three_power <= (end - 1) / 3 &&
        table.three_count < kMaxThreePowers
    ) {
        three_power *= 3;
        table.three_tower_mod[table.three_count++] =
            tower_mod(three_power);
    }
    for (std::size_t index = 0; index < kProjectionPrimes.size(); ++index) {
        const u64 prime = kProjectionPrimes[index];
        u64 power = 1;
        int count = 0;
        while (power <= (end - 1) / prime && count < kMaxPrimePowers) {
            power *= prime;
            table.tower_mod[index][count] = tower_mod(power);
            ++count;
        }
        table.counts[index] = count;
    }
    for (const std::uint32_t prime : trial_primes()) {
        if (prime <= kProjectionPrimes.back()) {
            continue;
        }
        if (prime > tail_prime_limit || table.tail_count >= kMaxTailProjectionPrimes) {
            break;
        }
        const int index = table.tail_count++;
        table.tail_primes.push_back(prime);
        table.tail_tower_mod.emplace_back();
        u64 power = 1;
        int exponent = 0;
        while (power <= (end - 1) / prime && exponent < kMaxPrimePowers) {
            power *= prime;
            table.tail_tower_mod[index][exponent] = tower_mod(power);
            ++exponent;
        }
    }
    return table;
}

bool cpu_projection_test(u64 p, int projection_count, std::uint32_t tail_prime_limit) {
    if (p <= 3 || p % 6 != 1) {
        return false;
    }

    const u64 p_minus_one = p - 1;
    const int twos = std::countr_zero(p_minus_one);
    const u64 two_power = u64(1) << twos;
    const u64 component = 3 * two_power;
    const u64 tower_residue = (twos & 1) == 0 ? two_power : 2 * two_power;
    const u64 inverse_two = (p + 1) / 2;
    u64 base = p - 3;
    base = multiply_mod(base, pow_mod(inverse_two, tower_residue, p), p);
    if (pow_mod(base, p_minus_one / component, p) != 1) {
        return false;
    }

    static const ProjectionTable table = make_projection_table(10'000'000'000'000'001ull, 10'000);
    const int limit = std::clamp(projection_count, 0, static_cast<int>(kProjectionPrimes.size()));
    for (int index = 0; index < limit; ++index) {
        const u64 prime = kProjectionPrimes[index];
        u64 quotient = p_minus_one;
        if (quotient % prime != 0) {
            continue;
        }
        int exponent = 0;
        do {
            quotient /= prime;
            ++exponent;
        } while (quotient % prime == 0);
        const u64 residue = table.tower_mod[index][exponent - 1];
        base = p - 3;
        base = multiply_mod(base, pow_mod(inverse_two, residue, p), p);
        if (pow_mod(base, quotient, p) != 1) {
            return false;
        }
    }
    for (int index = 0; index < table.tail_count; ++index) {
        const u64 prime = table.tail_primes[index];
        if (prime > tail_prime_limit) {
            break;
        }
        u64 quotient = p_minus_one;
        if (quotient % prime != 0) {
            continue;
        }
        int exponent = 0;
        do {
            quotient /= prime;
            ++exponent;
        } while (quotient % prime == 0);
        const u64 residue = table.tail_tower_mod[index][exponent - 1];
        base = multiply_mod(p - 3, pow_mod(inverse_two, residue, p), p);
        if (pow_mod(base, quotient, p) != 1) {
            return false;
        }
    }
    return true;
}

bool cpu_three_primary_projection_test(u64 p) {
    if (p <= 3 || p % 3 != 1) {
        return false;
    }
    u64 quotient = p - 1;
    u64 component = 1;
    int exponent = 0;
    do {
        quotient /= 3;
        component *= 3;
        ++exponent;
    } while (quotient % 3 == 0);
    if (exponent == 1) {
        // The combined 3*2^v2(p-1) base projection already covers this.
        return true;
    }
    const u64 tower_residue = tower_mod(component);
    const HostMontgomery montgomery(p);
    const u64 target = montgomery.transform(p - 3);
    const u64 inverse_two = (montgomery.one & 1) == 0
        ? montgomery.one >> 1
        : (montgomery.one + p) >> 1;
    const u64 inverse_power =
        montgomery.power_transformed(inverse_two, tower_residue);
    const u64 base = montgomery.multiply(target, inverse_power);
    return montgomery.power_transformed(base, quotient) == montgomery.one;
}

} // namespace fast2power
