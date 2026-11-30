"""Independent verification of Table 1 candidate counts (no resultants).

Method A: divisor-residue dynamic programming, without divisor enumeration.
Method B: direct enumeration of odd divisors and admissible powers of 2.
The two methods use different parity implementations (exact binomial versus
the binary digit criterion for binomial parity).
"""

import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path


FACTORS = {
    3: {2: 17, 3: 3},
    4: {2: 37, 3: 10},
    5: {2: 65, 3: 12, 5: 7},
    6: {2: 92, 3: 23, 5: 16},
    7: {2: 122, 3: 35, 5: 18, 7: 11},
    8: {2: 185, 3: 39, 5: 20, 7: 22},
    9: {2: 247, 3: 73, 5: 22, 7: 24},
    10: {2: 298, 3: 103, 5: 41, 7: 26},
    11: {2: 348, 3: 111, 5: 57, 7: 28, 11: 19},
    12: {2: 430, 3: 140, 5: 61, 7: 30, 11: 34},
}
EXPECTED = dict(zip(range(3, 13),
                    [2, 18, 156, 308, 4101, 48308, 85130, 88447,
                     1883836, 9485092]))
OUTPUT = Path(__file__).with_suffix(".json")


def parity_binomial(d, e):
    """Whether (M(d,e)+1)/2 is an integer, using exact integer binomials."""
    return (math.comb(d + e - 1, e) +
            math.comb(d + e - 2, e - 1) + 1) % 2 == 0


def parity_binary(d, e):
    """Independent binomial-parity criterion; M must be odd."""
    a = ((d + e - 1) & e) == e
    b = ((d + e - 2) & (e - 1)) == e - 1
    return a != b


def is_divisor_from_factors(d, factors):
    for p, bound in factors.items():
        exponent = 0
        while d % p == 0:
            exponent += 1
            d //= p
        if exponent > bound:
            return False
    return d == 1


def residue_dp(factors, period):
    distribution = [0] * period
    distribution[1] = 1
    for prime, exponent in factors.items():
        prime_residues = Counter(pow(prime, a, period)
                                 for a in range(exponent + 1))
        updated = [0] * period
        for residue, multiplicity in enumerate(distribution):
            if multiplicity:
                for prime_residue, prime_multiplicity in prime_residues.items():
                    updated[residue * prime_residue % period] += (
                        multiplicity * prime_multiplicity)
        distribution = updated
    return distribution


def direct_odd_divisor_enumeration(e, factors, period):
    bit_count = e.bit_length()
    assert period == 1 << bit_count
    # Residue zero never satisfies the parity condition.  Thus powers 2^a
    # with a >= bit_count cannot occur in a candidate.  Also discard an a
    # if no odd residue can meet the independent binary parity test.
    assert not parity_binary(0, e)
    admissible_twos = [
        a for a in range(min(factors[2], bit_count - 1) + 1)
        if any(parity_binary(odd << a, e)
               for odd in range(1, period, 2))
    ]
    odd_power_lists = [
        [prime ** a for a in range(exponent + 1)]
        for prime, exponent in factors.items() if prime != 2
    ]
    counts = {a: 0 for a in admissible_twos}
    before_cutoff = {a: 0 for a in admissible_twos}
    lower = {a: None for a in admissible_twos}
    upper = {a: None for a in admissible_twos}
    tested_dimensions = 0
    odd_divisors = 0
    exact_binomial_checks = 0
    threshold = 3 * e + 1
    for factors_of_divisor in itertools.product(*odd_power_lists):
        odd = math.prod(factors_of_divisor)
        odd_divisors += 1
        for a in admissible_twos:
            d = odd << a
            tested_dimensions += 1
            good = parity_binary(d, e)
            # Full exact-binomial cross-check for every enumerated dimension
            # through e=10; bounded deterministic samples for e=11,12.
            if e <= 10 or odd_divisors <= 128:
                assert good == parity_binomial(d, e), (e, d)
                exact_binomial_checks += 1
            if good:
                before_cutoff[a] += 1
                if d >= threshold:
                    counts[a] += 1
                    if lower[a] is None or d < lower[a]:
                        lower[a] = d
                    if upper[a] is None or d > upper[a]:
                        upper[a] = d
    # Independently evaluate exact binomials at every attained extreme.
    for d in list(lower.values()) + list(upper.values()):
        if d is not None:
            assert parity_binomial(d, e)
            exact_binomial_checks += 1
    return {
        "count": sum(counts.values()),
        "count_before_dimension_cutoff": sum(before_cutoff.values()),
        "count_by_two_adic_valuation": counts,
        "admissible_two_adic_valuations": admissible_twos,
        "odd_divisors_enumerated": odd_divisors,
        "dimensions_tested_after_pruning": tested_dimensions,
        "exact_binomial_checks": exact_binomial_checks,
        "minimum_by_two_adic_valuation": lower,
        "maximum_by_two_adic_valuation": upper,
    }


def main():
    rows = []
    output = {
        "scope": "Candidate counts only, conditional on supplied C factorizations",
        "parity_proof": (
            "For T=2^bit_length(e)>e, (1+z)^T=1+z^T over F_2. "
            "Hence binomial(n+T,k)=binomial(n,k) modulo 2 for k<T. "
            "Both terms of M(d,e) have k<T, so the integrality condition "
            "has period T in d. Residue zero is inadmissible, which "
            "excludes all two-adic valuations a>=bit_length(e). "
            "The binary criterion follows by multiplying "
            "(1+z)^(2^j)=1+z^(2^j) over the nonzero bits of n."
        ),
        "rows": rows,
    }
    for e, factors in FACTORS.items():
        start = time.perf_counter()
        period = 1 << e.bit_length()
        allowed = [r for r in range(period) if parity_binomial(r, e)]
        assert all(parity_binomial(r, e) == parity_binary(r, e)
                   for r in range(period))
        distribution = residue_dp(factors, period)
        total_divisors = math.prod(a + 1 for a in factors.values())
        assert sum(distribution) == total_divisors
        dp_before_cutoff = sum(distribution[r] for r in allowed)
        excluded_small = [
            d for d in range(1, 3 * e + 1)
            if is_divisor_from_factors(d, factors) and parity_binomial(d, e)
        ]
        dp_count = dp_before_cutoff - len(excluded_small)
        direct = direct_odd_divisor_enumeration(e, factors, period)
        assert direct["count"] == dp_count == EXPECTED[e], (e, direct, dp_count)
        assert direct["count_before_dimension_cutoff"] == dp_before_cutoff
        row = {
            "e": e,
            "C_factorization": factors,
            "expected_count": EXPECTED[e],
            "period": period,
            "allowed_residues": allowed,
            "all_divisors_count": total_divisors,
            "dp_distribution": distribution,
            "dp_count_before_dimension_cutoff": dp_before_cutoff,
            "excluded_small_dimensions": excluded_small,
            "dp_count": dp_count,
            "direct": direct,
            "all_checks_passed": True,
            "seconds": round(time.perf_counter() - start, 3),
        }
        rows.append(row)
        OUTPUT.write_text(json.dumps(output, indent=2))
        print(json.dumps({
            "e": e, "count": dp_count, "expected": EXPECTED[e],
            "odd_divisors_enumerated": direct["odd_divisors_enumerated"],
            "dimensions_tested": direct["dimensions_tested_after_pruning"],
            "seconds": row["seconds"],
        }), flush=True)
    print("ALL COUNTS VERIFIED; JSON: " + str(OUTPUT), flush=True)


if __name__ == "__main__":
    main()
