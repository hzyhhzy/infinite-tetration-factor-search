#!/usr/bin/env python3
"""Independent exact oracle for the 2-tower-plus-3 search.

This file intentionally does not import or translate the C++/CUDA
implementation.  It uses Python arbitrary-precision arithmetic and SymPy's
independent primality/factorisation routines to compute

    T = 2 ↑↑ infinity

modulo finite integers.  For a prime p, the exact factor condition is

    2^(T mod (p - 1)) == -3 (mod p).

The default run is a small CPU-only smoke test.  A one-million-integer audit
near 2^40, matching one of the validation ranges used during development, is:

    python tools/independent_exact_oracle.py --start 1099511627776 --span 1000000 --q-limit 10000

To compare every tested prime with the optional non-production C++ adapter:

    python tools/independent_exact_oracle.py --start 1099511627776 --span 1000000 --q-limit 10000 --probe build/independent_exact_probe

Build the validation adapter with:

    cmake --build build --config Release --target independent_exact_probe

On a single-config Linux build the executable is normally
``build/independent_exact_probe``.  With the Visual Studio generator use
``build/Release/independent_exact_probe.exe``.

The adapter can alternatively be compiled directly:

    c++ -O3 -std=c++20 -Iinclude tools/independent_exact_probe.cpp src/number_theory.cpp -o build/independent_exact_probe

Run the Windows equivalent from a Visual Studio Developer PowerShell:

    cl /nologo /std:c++20 /O2 /EHsc /Iinclude tools\\independent_exact_probe.cpp src\\number_theory.cpp /Fe:build\\independent_exact_probe.exe
"""

from __future__ import annotations

import argparse
import collections
import functools
import math
import pathlib
import subprocess
import sys
from collections.abc import Iterator

try:
    import sympy
except ImportError as error:  # pragma: no cover - exercised only without dep
    raise SystemExit(
        "SymPy is required. Install it with: python -m pip install sympy"
    ) from error


MINIMUM_PRODUCTION_P = 1 << 40
MAXIMUM_PRODUCTION_P_EXCLUSIVE = 1 << 62
DEFAULT_SPAN = 10_000


def valuation_two(value: int) -> int:
    """Return v2(value), for a positive integer."""
    if value <= 0:
        raise ValueError("valuation_two requires a positive integer")
    return (value & -value).bit_length() - 1


@functools.cache
def carmichael_odd(value: int) -> int:
    """Carmichael lambda for an odd positive integer."""
    if value <= 0 or value % 2 == 0:
        raise ValueError("carmichael_odd requires a positive odd integer")
    result = 1
    for prime, exponent in sympy.factorint(value).items():
        component = (prime - 1) * prime ** (exponent - 1)
        result = math.lcm(result, component)
    return result


@functools.cache
def tower_mod(modulus: int) -> int:
    """Return the eventually stable infinite base-2 tower modulo modulus.

    For the odd part, Euler/Carmichael reduction is valid because 2 is a
    unit.  For the 2-primary part, a sufficiently tall tower is zero.  The
    final expression is an explicit two-modulus CRT lift.
    """
    if modulus <= 0:
        raise ValueError("tower_mod requires a positive modulus")
    if modulus <= 2:
        return 0

    twos = valuation_two(modulus)
    odd = modulus >> twos
    odd_residue = (
        0
        if odd == 1
        else pow(2, tower_mod(carmichael_odd(odd)), odd)
    )
    if twos == 0:
        return odd_residue

    two_power = 1 << twos
    # x = odd_residue (mod odd), x = 0 (mod 2^twos).
    crt_digit = (
        -odd_residue * pow(odd, -1, two_power)
    ) % two_power
    return odd_residue + odd * crt_digit


def component_projection_keep(p: int, component: int) -> bool:
    """Necessary divisor projection for one prime-power component."""
    if p <= 3 or component <= 0 or (p - 1) % component != 0:
        return False
    residue = tower_mod(component)
    inverse_power = pow(2, -residue, p)
    base = (-3 * inverse_power) % p
    return pow(base, (p - 1) // component, p) == 1


def base_projection_keep(p: int) -> bool:
    """Full 2-primary plus one 3-primary projection."""
    if p <= 3 or p % 6 != 1:
        return False
    twos = valuation_two(p - 1)
    component = 3 << twos
    return component_projection_keep(p, component)


def prime_power_in(value: int, prime: int) -> tuple[int, int]:
    """Return (prime**exponent, exponent) for the power dividing value."""
    power = 1
    exponent = 0
    while value % prime == 0:
        value //= prime
        power *= prime
        exponent += 1
    return power, exponent


def odd_projection_components(
    p: int,
    q_limit: int,
    *,
    include_three: bool,
) -> Iterator[tuple[int, int, int]]:
    """Yield (q, q**e, e) components used after the base projection."""
    p_minus_one = p - 1
    first = 3 if include_three else 5
    for raw_prime in sympy.primerange(first, q_limit + 1):
        prime = int(raw_prime)
        if p_minus_one % prime != 0:
            continue
        power, exponent = prime_power_in(p_minus_one, prime)
        # The base projection already covers exactly one factor of 3.
        if prime == 3 and exponent == 1:
            continue
        yield prime, power, exponent


def projected_keep(p: int, q_limit: int) -> bool:
    """Match all lossless front-end projections through q_limit."""
    if not base_projection_keep(p):
        return False
    return all(
        component_projection_keep(p, component)
        for _, component, _ in odd_projection_components(
            p, q_limit, include_three=True
        )
    )


def projected_keep_without_three(p: int, q_limit: int) -> bool:
    """Projection result emitted by the C++ adapter's q<=limit column.

    The production cubic pipeline has a separate full 3-primary stage, while
    cpu_projection_test covers the base and q>=5 stages.  Keeping this
    distinction explicit prevents a misleading adapter comparison.
    """
    if not base_projection_keep(p):
        return False
    return all(
        component_projection_keep(p, component)
        for _, component, _ in odd_projection_components(
            p, q_limit, include_three=False
        )
    )


def three_primary_keep(p: int) -> bool:
    power, exponent = prime_power_in(p - 1, 3)
    return exponent == 1 or component_projection_keep(p, power)


def is_exact_factor(p: int) -> bool:
    """Direct, unsieved factor predicate for a prime candidate."""
    return bool(
        sympy.isprime(p)
        and pow(2, tower_mod(p - 1), p) == p - 3
    )


def ceil_sqrt(value: int) -> int:
    root = math.isqrt(value)
    return root if root * root == value else root + 1


def enumerate_prime_representations(
    start: int,
    end: int,
    split_primes: set[int],
) -> tuple[int, dict[int, list[tuple[int, int]]]]:
    """Enumerate 4p=A^2+27M^2 without using the CUDA residue streams."""
    representations: dict[int, list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )
    enumerated = 0
    four_lo = 4 * start
    four_hi = 4 * end
    maximum_m = math.isqrt((four_hi - 2) // 27)
    for m in range(1, maximum_m + 1):
        term = 27 * m * m
        if term >= four_hi:
            continue
        low_square = max(1, four_lo - term)
        high_square = four_hi - 1 - term
        minimum_a = ceil_sqrt(low_square)
        maximum_a = math.isqrt(high_square)
        # A and M have the same parity exactly when the numerator is
        # divisible by four.
        a = minimum_a + ((m - minimum_a) & 1)
        while a <= maximum_a:
            p = (a * a + term) // 4
            enumerated += 1
            if p in split_primes:
                representations[p].append((a, m))
            a += 2
    return enumerated, representations


def canonical_l(a: int) -> int:
    """Choose the sign satisfying L == 1 (mod 3)."""
    return a if a % 3 == 1 else -a


def cubic_form_condition(a: int, m: int) -> bool:
    l = canonical_l(a)
    return (l % 12, m % 12) in {
        (7, 1),
        (7, 11),
        (1, 5),
        (1, 7),
        (4, 6),
        (10, 0),
    }


def quartic_form_condition(a: int, m: int) -> bool:
    l = canonical_l(a)
    return (l % 24, m % 24) in {
        (1, 5),
        (1, 19),
        (10, 12),
        (13, 7),
        (13, 17),
        (22, 0),
    }


def validate_forms(
    start: int,
    end: int,
    split_primes: list[int],
) -> tuple[int, int, int, int]:
    split_set = set(split_primes)
    enumerated, representations = enumerate_prime_representations(
        start, end, split_set
    )
    unique_failures = 0
    cubic_failures = 0
    quartic_failures = 0
    for p in split_primes:
        found = representations.get(p, [])
        if len(found) != 1:
            unique_failures += 1
            continue
        a, m = found[0]
        direct_cubic = (
            pow(
                (-3 * pow(2, -1, p)) % p,
                (p - 1) // 3,
                p,
            )
            == 1
        )
        if cubic_form_condition(a, m) != direct_cubic:
            cubic_failures += 1
        if direct_cubic and valuation_two(p - 1) >= 2:
            direct_quartic = pow(p - 3, (p - 1) // 4, p) == 1
            if quartic_form_condition(a, m) != direct_quartic:
                quartic_failures += 1
    return (
        enumerated,
        unique_failures,
        cubic_failures,
        quartic_failures,
    )


def validate_direct_finite_height(limit: int) -> int:
    """Cross-check the oracle with an actually materialised tower exponent.

    t5 = 2^65536 occupies only 8193 bytes.  Therefore Python can evaluate
    t6 mod n using that exact exponent, without reducing it modulo phi/lambda.
    In the requested small range t6 has already reached the stable residue.
    """
    if limit <= 0:
        return 0
    exact_t5 = 1 << 65_536
    failures = 0
    for modulus in range(1, limit + 1):
        height_six = pow(2, exact_t5, modulus)
        failures += tower_mod(modulus) != height_six
    return failures


def chunks(values: list[int], size: int) -> Iterator[list[int]]:
    for begin in range(0, len(values), size):
        yield values[begin : begin + size]


def resolve_probe(raw_path: str) -> pathlib.Path:
    supplied = pathlib.Path(raw_path)
    candidates = [supplied]
    if not supplied.is_absolute():
        repository = pathlib.Path(__file__).resolve().parents[1]
        candidates.append(repository / supplied)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"probe executable not found: {raw_path}")


def compare_probe(
    probe: pathlib.Path,
    primes: list[int],
    q_limit: int,
    batch_size: int,
) -> int:
    """Compare the C++ adapter with independently calculated expectations."""
    failures = 0
    for batch in chunks(primes, batch_size):
        completed = subprocess.run(
            [str(probe), *(str(value) for value in batch)],
            check=True,
            capture_output=True,
            text=True,
        )
        rows = [
            tuple(int(field) for field in line.split())
            for line in completed.stdout.splitlines()
            if line.strip()
        ]
        if len(rows) != len(batch):
            raise RuntimeError(
                f"probe returned {len(rows)} rows for {len(batch)} inputs"
            )
        for row, expected_p in zip(rows, batch, strict=True):
            if len(row) != 7:
                raise RuntimeError(
                    f"expected seven probe columns, got: {row}"
                )
            (
                p,
                prime,
                base,
                nonthree_projection,
                classic,
                incremental,
                residue,
            ) = row
            expected_exact = int(is_exact_factor(expected_p))
            expected = (
                expected_p,
                1,
                int(base_projection_keep(expected_p)),
                int(
                    projected_keep_without_three(
                        expected_p, q_limit
                    )
                ),
                expected_exact,
                expected_exact,
                tower_mod(expected_p - 1),
            )
            if (
                p != expected_p
                or prime != 1
                or row != expected
            ):
                failures += 1
                if failures <= 8:
                    print(
                        "  probe mismatch:",
                        row,
                        "expected",
                        expected,
                    )
    return failures


def parse_integer(text: str) -> int:
    """Accept decimal integers and Python-style 0x/0o/0b prefixes."""
    return int(text.replace("_", ""), 0)


def parse_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--start",
        type=parse_integer,
        default=MINIMUM_PRODUCTION_P,
        help="inclusive interval start (default: 2^40)",
    )
    parser.add_argument(
        "--span",
        type=parse_integer,
        default=DEFAULT_SPAN,
        help=f"interval width (default: {DEFAULT_SPAN})",
    )
    parser.add_argument(
        "--q-limit",
        type=parse_integer,
        default=10_000,
        help="complete odd-prime projections through this value",
    )
    parser.add_argument(
        "--skip-forms",
        action="store_true",
        help="skip independent quadratic-form enumeration",
    )
    parser.add_argument(
        "--finite-height-limit",
        type=parse_integer,
        default=64,
        help="direct exact-exponent tower checks for moduli 1..N",
    )
    parser.add_argument(
        "--probe",
        help=(
            "optional independent_exact_probe executable for per-prime "
            "comparison"
        ),
    )
    parser.add_argument(
        "--probe-batch",
        type=parse_integer,
        default=300,
        help="arguments sent to the optional probe per process",
    )
    parser.add_argument(
        "--show-final",
        type=parse_integer,
        default=8,
        help="print at most this many q-filter survivors",
    )
    options = parser.parse_args()
    if options.span <= 0:
        parser.error("--span must be positive")
    if options.q_limit < 3 or options.q_limit > 100_000:
        parser.error("--q-limit must be in [3, 100000]")
    if options.finite_height_limit < 0:
        parser.error("--finite-height-limit must be nonnegative")
    if options.probe_batch <= 0:
        parser.error("--probe-batch must be positive")
    if options.probe and options.q_limit != 10_000:
        parser.error(
            "the current independent_exact_probe adapter has a fixed "
            "--q-limit of 10000"
        )
    end = options.start + options.span
    if (
        options.start < 5
        or end > MAXIMUM_PRODUCTION_P_EXCLUSIVE
    ):
        parser.error("require 5 <= start < start+span <= 2^62")
    return options


def main() -> int:
    options = parse_options()
    start = options.start
    end = start + options.span
    all_primes = [
        int(value) for value in sympy.primerange(start, end)
    ]
    split_primes = [p for p in all_primes if p % 6 == 1]

    base_survivors: list[int] = []
    final_survivors: list[int] = []
    v2_counts: collections.Counter[int] = collections.Counter()
    exercised_q: set[int] = set()
    component_tests = 0
    higher_power_tests = 0

    for p in split_primes:
        if not base_projection_keep(p):
            continue
        base_survivors.append(p)
        v2_counts[valuation_two(p - 1)] += 1
        keep = True
        for prime, component, exponent in odd_projection_components(
            p, options.q_limit, include_three=True
        ):
            exercised_q.add(prime)
            component_tests += 1
            higher_power_tests += exponent >= 2
            if not component_projection_keep(p, component):
                keep = False
                break
        if keep:
            final_survivors.append(p)

    exact_factors = [
        p for p in final_survivors if is_exact_factor(p)
    ]
    failures = 0

    print(
        f"interval=[{start},{end}) span={options.span}, "
        f"q-limit={options.q_limit}"
    )
    print(
        f"primes={len(all_primes)}, p==1(mod 6)={len(split_primes)}, "
        f"base={len(base_survivors)}, q-filter={len(final_survivors)}, "
        f"exact-factors={len(exact_factors)}"
    )
    print(
        "base survivors by v2: "
        + (
            ", ".join(
                f"{key}:{value}"
                for key, value in sorted(v2_counts.items())
            )
            or "-"
        )
    )
    print(
        f"odd component tests={component_tests}, "
        f"higher-prime-power tests={higher_power_tests}, "
        f"distinct q exercised={len(exercised_q)}"
    )
    if options.show_final > 0:
        print(
            "q-filter survivor examples:",
            final_survivors[: options.show_final] or "-",
        )
    print("exact factors:", exact_factors or "-")

    if options.finite_height_limit == 0:
        print("direct finite-height check: skipped")
    else:
        direct_failures = validate_direct_finite_height(
            options.finite_height_limit
        )
        failures += direct_failures
        print(
            f"direct finite-height moduli=1.."
            f"{options.finite_height_limit}: failures={direct_failures}"
        )

    if not options.skip_forms:
        (
            representation_count,
            unique_failures,
            cubic_failures,
            quartic_failures,
        ) = validate_forms(start, end, split_primes)
        form_failures = (
            unique_failures + cubic_failures + quartic_failures
        )
        failures += form_failures
        print(
            f"form representations={representation_count}, "
            f"split-prime uniqueness failures={unique_failures}, "
            f"cubic equivalence failures={cubic_failures}, "
            f"quartic equivalence failures={quartic_failures}"
        )

    if options.probe:
        probe = resolve_probe(options.probe)
        probe_failures = compare_probe(
            probe,
            split_primes,
            options.q_limit,
            options.probe_batch,
        )
        failures += probe_failures
        print(
            f"probe={probe}: values={len(split_primes)}, "
            f"failures={probe_failures}"
        )

    print(
        f"RESULT: {'PASS' if failures == 0 else 'FAIL'} "
        f"({failures} failures)"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
