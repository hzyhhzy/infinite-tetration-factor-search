#!/usr/bin/env python3
"""Independent exhaustive validator for the cubic-form CUDA generator.

This deliberately does not import or share implementation code with
src/cubic_form_bench.cu.  It compares:

  1. direct modular character tests on every prime p below --limit; and
  2. an independent enumeration of 4p = A^2 + 27M^2.

The tested necessary conditions for a factor of 2^^infinity + 3 are

  12^((p-1)/3) == 1 (mod p), and
  (-3)^((p-1)/2^v2(p-1)) == 1 (mod p).

The second condition is Adam Goucher's full 2-primary projection.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
from dataclasses import dataclass


CUBIC_PAIRS_MOD_12 = {
    (7, 1),
    (7, 11),
    (1, 5),
    (1, 7),
    (4, 6),
    (10, 0),
}

# This is the combined cubic and quartic condition, not the quartic
# condition in isolation.
CUBIC_QUARTIC_PAIRS_MOD_24 = {
    (1, 5),
    (1, 19),
    (10, 12),
    (13, 7),
    (13, 17),
    (22, 0),
}

FORM_WHEEL_PRIMES = (7, 13, 19, 31)


def prime_sieve(limit: int) -> bytearray:
    result = bytearray(b"\x01") * limit
    if limit:
        result[0] = 0
    if limit > 1:
        result[1] = 0
    for p in range(2, math.isqrt(limit - 1) + 1):
        if result[p]:
            begin = p * p
            result[begin:limit:p] = b"\x00" * (
                (limit - 1 - begin) // p + 1
            )
    return result


def is_prime_u64(value: int) -> bool:
    """Deterministic Miller--Rabin for unsigned 64-bit integers."""
    if value < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % small == 0:
            return value == small
    odd = value - 1
    shifts = valuation_two(odd)
    odd >>= shifts
    for base in (2, 325, 9375, 28178, 450775, 9780504, 179526502):
        if base % value == 0:
            continue
        x = pow(base, odd, value)
        if x in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            x = x * x % value
            if x == value - 1:
                break
        else:
            return False
    return True


def valuation_two(value: int) -> int:
    return (value & -value).bit_length() - 1


def canonical_l(a: int) -> int:
    """Choose the sign of A for which L == 1 (mod 3)."""
    assert a % 3
    result = a if a % 3 == 1 else -a
    assert result % 3 == 1
    return result


def cubic_form_condition(a: int, m: int) -> bool:
    return (canonical_l(a) % 12, m % 12) in CUBIC_PAIRS_MOD_12


def cubic_quartic_form_condition(a: int, m: int) -> bool:
    return (
        canonical_l(a) % 24,
        m % 24,
    ) in CUBIC_QUARTIC_PAIRS_MOD_24


def positive_a_residues(m_mod_12: int) -> tuple[int, int] | None:
    """Independent transcription of the intended positive-A streams."""
    if m_mod_12 in (1, 11):
        return (5, 7)
    if m_mod_12 in (5, 7):
        return (1, 11)
    if m_mod_12 == 6:
        return (4, 8)
    if m_mod_12 == 0:
        return (2, 10)
    return None


def direct_cubic(p: int) -> bool:
    return p % 3 == 1 and pow(12, (p - 1) // 3, p) == 1


def direct_quartic(p: int) -> bool:
    assert valuation_two(p - 1) >= 2
    return pow(p - 3, (p - 1) // 4, p) == 1


def direct_two_primary(p: int) -> bool:
    k = valuation_two(p - 1)
    return pow(p - 3, (p - 1) >> k, p) == 1


def wheel_keep(p: int) -> bool:
    return all(p % q for q in FORM_WHEEL_PRIMES)


def enumerate_all_prime_representations(
    limit: int, is_prime: bytearray
) -> dict[int, list[tuple[int, int]]]:
    """Enumerate every positive (A,M), without using any character residues."""
    result: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    four_hi = 4 * limit
    m_max = math.isqrt((four_hi - 1) // 27)
    for m in range(1, m_max + 1):
        term = 27 * m * m
        a_max = math.isqrt(four_hi - 1 - term)
        # A and M must have the same parity for the numerator to be divisible
        # by four.  Walking by two is independent of the mod-12 generator.
        a = 1 if m & 1 else 2
        for a in range(a, a_max + 1, 2):
            numerator = a * a + term
            if numerator & 3:
                continue
            p = numerator >> 2
            if p < limit and is_prime[p]:
                result[p].append((a, m))
    return result


def representations_of_prime(p: int) -> list[tuple[int, int]]:
    """Find positive representations without using the residue tables."""
    result: list[tuple[int, int]] = []
    four_p = 4 * p
    for m in range(1, math.isqrt((four_p - 1) // 27) + 1):
        remainder = four_p - 27 * m * m
        a = math.isqrt(remainder)
        if a > 0 and a * a == remainder:
            result.append((a, m))
    return result


@dataclass(frozen=True)
class Mode:
    name: str
    maximum_v2: int | None


MODES = (
    Mode("k<=2", 2),
    Mode("k<=3", 3),
    Mode("k<10", 9),
    Mode("full", None),
)


def mode_accepts_k(mode: Mode, k: int) -> bool:
    return mode.maximum_v2 is None or k <= mode.maximum_v2


def enumerate_generator(
    limit: int, mode: Mode
) -> tuple[collections.Counter[int], collections.Counter[int]]:
    """Replicate the mathematical output of the CUDA form streams.

    The first counter is after the form/wheel/v2 filters but before the
    expensive 2^k-character test for k >= 3.  The second is the accepted
    output after that test.  Values are not primality filtered.
    """
    raw: collections.Counter[int] = collections.Counter()
    accepted: collections.Counter[int] = collections.Counter()
    four_hi = 4 * limit
    m_max = math.isqrt((four_hi - 2) // 27)
    for m in range(1, m_max + 1):
        residues = positive_a_residues(m % 12)
        if residues is None:
            continue
        term = 27 * m * m
        a_max = math.isqrt(four_hi - 1 - term)
        for wanted in residues:
            for a in range(wanted, a_max + 1, 12):
                numerator = a * a + term
                assert numerator % 4 == 0
                p = numerator >> 2
                if p <= 3 or not wheel_keep(p):
                    continue
                k = valuation_two(p - 1)
                if k < 1 or not mode_accepts_k(mode, k):
                    continue
                if k >= 2 and not cubic_quartic_form_condition(a, m):
                    continue
                raw[p] += 1
                if k <= 2 or direct_two_primary(p):
                    accepted[p] += 1
    return raw, accepted


def sample(values: list[object], count: int = 8) -> str:
    return ", ".join(map(str, values[:count])) or "-"


def validate_high_k(high_k_limit: int, minimum_k: int = 10) -> list[object]:
    """Exercise the rarely reached full-mode branch above the sieve range."""
    modulus = 1 << minimum_k
    targets: list[tuple[int, int, int, int]] = []
    failures: list[object] = []
    prime_count = 0
    for p in range(1 + modulus, high_k_limit, modulus):
        if not is_prime_u64(p):
            continue
        prime_count += 1
        if not direct_cubic(p) or not direct_two_primary(p):
            continue
        k = valuation_two(p - 1)
        reps = representations_of_prime(p)
        if len(reps) != 1:
            failures.append(("high-k representation", p, k, reps))
            continue
        a, m = reps[0]
        residues = positive_a_residues(m % 12)
        generated = (
            residues is not None
            and a % 12 in residues
            and cubic_form_condition(a, m)
            and cubic_quartic_form_condition(a, m)
            and direct_two_primary(p)
        )
        if not generated:
            failures.append(("high-k generator", p, k, a, m))
        targets.append((p, k, a, m))
    print(
        f"targeted k>={minimum_k} scan below {high_k_limit}:"
        f" primes_in_progression={prime_count}, targets={len(targets)},"
        f" failures={len(failures)}, examples={sample(targets)}"
    )
    return failures


def validate(limit: int, high_k_limit: int) -> int:
    if limit < 100:
        raise ValueError("--limit must be at least 100")

    is_prime = prime_sieve(limit)
    primes = [p for p in range(5, limit, 2) if is_prime[p]]
    representations = enumerate_all_prime_representations(limit, is_prime)
    failures = 0

    split_primes = [p for p in primes if p % 3 == 1]
    bad_rep_count = [
        (p, representations.get(p, []))
        for p in split_primes
        if len(representations.get(p, [])) != 1
    ]
    if bad_rep_count:
        failures += len(bad_rep_count)
    print(
        "representation uniqueness:"
        f" split_primes={len(split_primes)}, failures={len(bad_rep_count)},"
        f" examples={sample(bad_rep_count)}"
    )

    cubic_mismatches: list[tuple[object, ...]] = []
    quartic_mismatches: list[tuple[object, ...]] = []
    sign_mismatches: list[tuple[object, ...]] = []
    k_counts: collections.Counter[int] = collections.Counter()
    target_by_mode: dict[str, set[int]] = {
        mode.name: set() for mode in MODES
    }

    for p in split_primes:
        reps = representations.get(p, [])
        if len(reps) != 1:
            continue
        a, m = reps[0]
        l = canonical_l(a)
        if l % 3 != 1 or abs(l) != a:
            sign_mismatches.append((p, a, m, l))
        cubic_direct = direct_cubic(p)
        cubic_form = cubic_form_condition(a, m)
        if cubic_direct != cubic_form:
            cubic_mismatches.append(
                (p, a, m, l % 12, m % 12, cubic_direct, cubic_form)
            )
        k = valuation_two(p - 1)
        if cubic_direct and k >= 2:
            quartic_direct = direct_quartic(p)
            quartic_form = cubic_quartic_form_condition(a, m)
            if quartic_direct != quartic_form:
                quartic_mismatches.append(
                    (
                        p,
                        k,
                        a,
                        m,
                        l % 24,
                        m % 24,
                        quartic_direct,
                        quartic_form,
                    )
                )
        if cubic_direct and direct_two_primary(p):
            k_counts[k] += 1
            if wheel_keep(p):
                for mode in MODES:
                    if mode_accepts_k(mode, k):
                        target_by_mode[mode.name].add(p)

    for label, mismatches in (
        ("canonical sign", sign_mismatches),
        ("cubic mod-12 iff direct cube", cubic_mismatches),
        ("combined quartic mod-24 iff direct fourth power", quartic_mismatches),
    ):
        failures += len(mismatches)
        print(
            f"{label}: failures={len(mismatches)},"
            f" examples={sample(mismatches)}"
        )

    print(
        "direct q=3 + full 2-primary targets by v2:"
        " "
        + ", ".join(f"k={k}:{k_counts[k]}" for k in sorted(k_counts))
    )

    full_count = sum(k_counts.values())
    high_k_count = sum(count for k, count in k_counts.items() if k >= 10)
    print(
        f"direct target total={full_count}, k>=10={high_k_count}"
        f" ({100.0 * high_k_count / full_count:.6f}%)"
    )

    for mode in MODES:
        raw, accepted = enumerate_generator(limit, mode)
        generated_primes = {
            p for p in accepted if p < limit and is_prime[p]
        }
        expected = target_by_mode[mode.name]
        missing = sorted(expected - generated_primes)
        extra = sorted(generated_primes - expected)
        duplicate_primes = sorted(
            (p, multiplicity)
            for p, multiplicity in accepted.items()
            if p < limit and is_prime[p] and multiplicity != 1
        )
        failures += len(missing) + len(extra) + len(duplicate_primes)

        composite_multiplicity = sum(
            multiplicity - 1
            for p, multiplicity in accepted.items()
            if (p >= limit or not is_prime[p]) and multiplicity > 1
        )
        print(
            f"{mode.name}: expected_primes={len(expected)},"
            f" generated_prime_values={len(generated_primes)},"
            f" raw_values={sum(raw.values())},"
            f" accepted_values={sum(accepted.values())},"
            f" missing={len(missing)}, extra={len(extra)},"
            f" duplicate_primes={len(duplicate_primes)},"
            f" repeated_composite_occurrences={composite_multiplicity}"
        )
        if missing:
            print(f"  missing examples: {sample(missing)}")
        if extra:
            print(f"  extra examples: {sample(extra)}")
        if duplicate_primes:
            print(f"  duplicate prime examples: {sample(duplicate_primes)}")

    excluded_small_targets = [
        p
        for p in FORM_WHEEL_PRIMES
        if p < limit
        and direct_cubic(p)
        and direct_two_primary(p)
    ]
    print(
        "wheel-prime targets excluded only because p equals a wheel factor:"
        f" {excluded_small_targets or '-'}"
    )
    if high_k_limit > limit:
        high_k_failures = validate_high_k(high_k_limit)
        failures += len(high_k_failures)
        if high_k_failures:
            print(f"  high-k failure examples: {sample(high_k_failures)}")
    print(f"RESULT: {'PASS' if failures == 0 else 'FAIL'} ({failures} failures)")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5_000_000)
    parser.add_argument("--high-k-limit", type=int, default=200_000_000)
    args = parser.parse_args()
    return validate(args.limit, args.high_k_limit)


if __name__ == "__main__":
    sys.exit(main())
