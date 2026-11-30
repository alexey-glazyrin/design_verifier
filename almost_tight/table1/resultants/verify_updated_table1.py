"""Exact verification of the updated Table 1, for 3 <= e <= 12.

Requires Python 3 and python-flint 0.9.0 (pip install python-flint).
Run: python verify_updated_table1.py
Or:  python verify_updated_table1.py 6 12

The complete bivariate resultant is computed. No specialization m=0 is
used to determine the denominator. All calculations use exact rationals.
"""
from __future__ import annotations

import json
import math
import sys
import time
from functools import reduce
from pathlib import Path

# Optional local installation; a normal pip installation also works.
local_dependencies = Path(__file__).resolve().parent / "table1_python_deps"
if local_dependencies.is_dir():
    sys.path.insert(0, str(local_dependencies))

import flint
from flint import fmpq, fmpq_mpoly_ctx, fmpz

EXPECTED = {
    3: ({2: 17, 3: 3}, 2),
    4: ({2: 37, 3: 10}, 18),
    5: ({2: 65, 3: 12, 5: 7}, 156),
    6: ({2: 92, 3: 23, 5: 16}, 308),
    7: ({2: 122, 3: 35, 5: 18, 7: 11}, 4101),
    8: ({2: 185, 3: 39, 5: 20, 7: 22}, 48308),
    9: ({2: 247, 3: 73, 5: 22, 7: 24}, 85130),
    10: ({2: 298, 3: 103, 5: 41, 7: 26}, 88447),
    11: ({2: 348, 3: 111, 5: 57, 7: 28, 11: 19}, 1883836),
    12: ({2: 430, 3: 140, 5: 61, 7: 30, 11: 34}, 9485092),
}


def factor_integer(value: int) -> dict[int, int]:
    return {int(p): int(a) for p, a in fmpz(value).factor()}


def candidate_count(e: int, value: int) -> int:
    """Count divisors d>=3e+1 with integral X1size, without listing them.

    Pascal and binary binomial parity give
      2*X1size = 1 + 2*C(d+e-2,e-1) + C(d+e-2,e),
      X1size integral iff (e & (d-2)) == 0.
    This condition has period 2**e.bit_length().
    """
    period = 1 << e.bit_length()
    counts = [0] * period
    counts[1] = 1
    factors = factor_integer(value)
    for prime, exponent in factors.items():
        updated = [0] * period
        powers = [pow(prime, j, period) for j in range(exponent + 1)]
        for residue, count in enumerate(counts):
            for power in powers:
                updated[residue * power % period] += count
        counts = updated
    assert sum(counts) == math.prod(a + 1 for a in factors.values())

    allowed = [(e & ((r - 2) % period)) == 0 for r in range(period)]
    # Independent exact binomial check for every residue class.
    for residue in range(period):
        dim = residue + period
        size_twice = (math.comb(dim + e - 1, e)
                      + math.comb(dim + e - 2, e - 1) + 1)
        assert allowed[residue] == (size_twice % 2 == 0)

    total = sum(count for r, count in enumerate(counts) if allowed[r])
    excluded = sum(value % dim == 0 and allowed[dim % period]
                   for dim in range(1, 3 * e + 1))
    return total - excluded


def verify(e: int, output_directory: Path) -> dict:
    assert e in EXPECTED
    started = time.perf_counter()
    ctx = fmpq_mpoly_ctx.get(("d", "m", "x"), "lex")
    d, m, x = ctx.gens()
    one, zero = ctx.constant(1), ctx.constant(0)

    def product(values):
        return reduce(lambda a, b: a * b, values, one)

    def gegenbauer(n):
        # C_n^(d/2)(x), with the manuscript's precise normalization.
        return sum((
            (-1)**j * product(d + 2*r for r in range(n - j))
            * x**(n - 2*j)
            / (math.factorial(j) * math.factorial(n - 2*j) * 2**j)
            for j in range(n//2 + 1)
        ), zero)

    rr = gegenbauer(e) + gegenbauer(e - 1)
    pp = rr + 1
    rr_terms = rr.to_dict()
    coeff = [ctx.from_dict({(a, 0, 0): c
                           for (a, b, j), c in rr_terms.items() if j == k})
             for k in range(e + 1)]
    n = (one + product(d + j for j in range(e))/math.factorial(e)
         + product(d + j for j in range(e - 1))/math.factorial(e - 1))/2
    assert n == (sum(coeff, zero) + 1)/2

    # If P(alpha)=0, h(alpha) is the spherical constant coefficient
    # of P(x)/(x-alpha). Compute the polynomial h without selecting a root.
    hh = zero
    for k in range(1, e + 1):
        for i in range((k - 1)//2 + 1):
            double_factorial = math.factorial(2*i)//(2**i * math.factorial(i))
            moment_denominator = product(d + 2*j for j in range(i))
            hh += (coeff[k] * double_factorial / moment_denominator
                   * x**(k - 1 - 2*i))

    derivative = sum((k * coeff[k] * x**(k - 1)
                      for k in range(1, e + 1)), zero)
    gg = n * hh - m * derivative
    print(f"e={e}: computing full resultant", flush=True)
    resultant = pp.resultant(gg, "x")
    assert all(j == 0 and a >= 2 for a, b, j in resultant.to_dict())
    hh_resultant = resultant / d**2
    assert resultant == d**2 * hh_resultant
    terms = hh_resultant.to_dict()

    constant_terms = {b: c for (a, b, j), c in terms.items() if a == 0}
    expected_constant = fmpq(2**(e*e - 2), e**(e + 2))
    assert constant_terms == {0: expected_constant}
    assert max(b for a, b, j in terms) == e

    denominator = math.lcm(*(int(c.q) for c in terms.values()))
    integer_coefficients = [denominator * c for c in terms.values()]
    assert all(c.q == 1 for c in integer_coefficients)
    assert math.gcd(denominator, *(int(c.p) for c in integer_coefficients)) == 1
    degree_d = int(max(a for a, b, j in terms))
    leading_m_zero = terms[(degree_d, 0, 0)]
    assert abs(leading_m_zero) == fmpq(1, denominator)
    constant_integer = denominator * expected_constant
    assert constant_integer.q == 1
    constant_integer = int(constant_integer.p)

    c_factors = factor_integer(constant_integer)
    count = candidate_count(e, constant_integer)
    wanted_factors, wanted_count = EXPECTED[e]
    result = {
        "e": e,
        "python_flint_version": flint.__version__,
        "method": "complete exact bivariate resultant; all coefficients",
        "H_terms": len(terms),
        "H_degree_d": degree_d,
        "H_degree_m": int(max(b for a, b, j in terms)),
        "H_at_d_zero": str(expected_constant),
        "L": str(denominator),
        "L_factorization": factor_integer(denominator),
        "leading_m_zero_coefficient": str(leading_m_zero),
        "C": str(constant_integer),
        "C_factorization": c_factors,
        "C_matches_table": c_factors == wanted_factors,
        "candidate_count": count,
        "candidate_count_matches_table": count == wanted_count,
        "checks": {
            "resultant_exactly_divisible_by_d_squared": True,
            "constant_term_correct_and_independent_of_m": True,
            "all_scaled_coefficients_integers": True,
            "denominator_minimal": True,
        },
        "seconds": round(time.perf_counter() - started, 6),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / f"e{e}_verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    coefficient_records = [[int(a), int(b), str(c.p), str(c.q)]
                           for (a, b, j), c in sorted(terms.items())]
    (output_directory / f"e{e}_H_coefficients.json").write_text(
        json.dumps({"variables": ["d", "m"],
                    "record_format": ["d_exponent", "m_exponent", "numerator", "denominator"],
                    "coefficients": coefficient_records}, separators=(",", ":")) + "\n",
        encoding="utf-8")
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    values = [int(arg) for arg in sys.argv[1:]] or list(range(3, 13))
    output = Path(__file__).resolve().parent / "updated_table1_verification"
    results = [verify(e, output) for e in values]
    if not all(r["C_matches_table"] and r["candidate_count_matches_table"] for r in results):
        raise SystemExit("A mismatch was found; inspect the JSON results.")
