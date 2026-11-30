"""Independent full irreducibility audit for Table 1, e=3,...,7.

Every polynomial is factored directly in Z[x] with FLINT.  In addition,
the previous finite-field certificates for e=6,7 are replayed with FLINT,
including exact coverage, coefficients, leading degrees and degree masks.
"""

import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "table1_python_deps"))
import flint
import sympy as sp

from check_structure_table1_candidates_v2 import FACTORS, EXPECTED

OUTPUT = Path(__file__).with_suffix(".json")
OLD_CERTIFICATE_FILES = {
    6: BASE / "check_structure_e6_irreducibility.json",
    7: BASE / "check_sdp_e7_irreducibility.json",
}


def candidate_dimensions(e):
    """Enumerate unique admissible divisors; use exact binomial parity."""
    factors = FACTORS[e]
    twos = range(min(factors[2], e.bit_length() - 1) + 1)
    odds = [[p ** a for a in range(exponent + 1)]
            for p, exponent in factors.items() if p != 2]
    result = []
    for power_tuple in itertools.product(*odds):
        odd = math.prod(power_tuple)
        for a in twos:
            d = odd << a
            if d < 3 * e + 1:
                continue
            if (math.comb(d + e - 1, e) +
                math.comb(d + e - 2, e - 1) + 1) % 2 == 0:
                result.append(d)
    result.sort()
    assert len(result) == len(set(result)) == EXPECTED[e]
    return result


def scaled_coefficients(e, d, sign):
    """Ascending coefficients of e! (C_e^(d/2)+C_(e-1)^(d/2)+sign)."""
    factorial_e = math.factorial(e)
    products = [1]
    for k in range(e):
        products.append(products[-1] * (d + 2 * k))
    coefficients = [0] * (e + 1)
    for n in (e, e - 1):
        for j in range(n // 2 + 1):
            denominator = math.factorial(j) * math.factorial(n - 2*j) * 2**j
            quotient, remainder = divmod(factorial_e, denominator)
            assert remainder == 0
            coefficients[n - 2*j] += (-1)**j * quotient * products[n-j]
    coefficients[0] += sign * factorial_e
    return coefficients


def primitive_coefficients(e, d, sign):
    scaled = scaled_coefficients(e, d, sign)
    content = math.gcd(*scaled)
    assert content > 0
    primitive = [coefficient // content for coefficient in scaled]
    assert math.gcd(*primitive) == 1
    assert primitive[-1] > 0
    return primitive


def possible_degree_mask(degrees, maximum):
    reachable = 1
    for degree in degrees:
        reachable |= reachable << degree
    return reachable & ((1 << (maximum + 1)) - 2)


def is_prime(n):
    return n >= 2 and all(n % k for k in range(2, math.isqrt(n) + 1))


def replay_old_certificate(e, primitive, certificate):
    assert certificate["status"] == "irreducible"
    assert [int(v) for v in certificate["primitive_coeffs"]] == primitive[::-1]
    mask = (1 << (e // 2 + 1)) - 2
    max_prime = 0
    for step in certificate["steps"]:
        p = step["p"]
        assert is_prime(p) and p > e
        assert primitive[-1] % p != 0
        reduction = flint.nmod_poly([c % p for c in primitive], p)
        assert reduction.degree() == e
        unit, factors = reduction.factor()
        reconstruction = flint.nmod_poly([int(unit)], p)
        degrees = []
        for factor, multiplicity in factors:
            reconstruction *= factor ** multiplicity
            degrees.extend([factor.degree()] * multiplicity)
        assert reconstruction == reduction
        assert sum(degrees) == e
        assert sorted(degrees) == sorted(step["degrees"])
        mask &= possible_degree_mask(degrees, e // 2)
        remaining = [r for r in range(1, e // 2 + 1) if mask & (1 << r)]
        assert remaining == step["possible_factor_degrees_after"]
        max_prime = max(max_prime, p)
    assert mask == 0
    return len(certificate["steps"]), max_prime


def verify_formula_symbolically(e):
    d, x = sp.symbols("d x")
    coefficients = scaled_coefficients(e, d, 0)
    actual = sum(c * x**j for j, c in enumerate(coefficients))
    expected = math.factorial(e) * (
        sp.gegenbauer(e, d / 2, x) + sp.gegenbauer(e - 1, d / 2, x)
    )
    assert sp.expand(actual - expected) == 0


def main():
    rows = []
    records = []
    overall_start = time.perf_counter()
    for e in range(3, 8):
        start = time.perf_counter()
        verify_formula_symbolically(e)
        dimensions = candidate_dimensions(e)
        expected_keys = {(d, name) for d in dimensions for name in ("P", "Q")}
        old = {}
        if e in OLD_CERTIFICATE_FILES:
            old_list = json.loads(OLD_CERTIFICATE_FILES[e].read_text())
            old = {(int(record["d"]), record["polynomial"]): record
                   for record in old_list}
            assert len(old) == len(old_list)
            assert set(old) == expected_keys
        native_count = 0
        replay_count = 0
        replay_steps = 0
        max_prime = 0
        for d in dimensions:
            for name, sign in (("P", 1), ("Q", -1)):
                primitive = primitive_coefficients(e, d, sign)
                polynomial = flint.fmpz_poly(primitive)
                assert polynomial.degree() == e
                content, factors = polynomial.factor()
                reconstruction = flint.fmpz_poly([content])
                for factor, multiplicity in factors:
                    reconstruction *= factor ** multiplicity
                assert reconstruction == polynomial
                assert int(content) == 1
                assert len(factors) == 1
                assert factors[0][0].degree() == e and factors[0][1] == 1
                native_count += 1
                replayed = False
                if old:
                    steps, prime = replay_old_certificate(e, primitive, old[d, name])
                    replay_count += 1
                    replay_steps += steps
                    max_prime = max(max_prime, prime)
                    replayed = True
                coefficient_hash = hashlib.sha256(
                    json.dumps(primitive, separators=(",", ":")).encode()
                ).hexdigest()
                records.append({
                    "e": e, "d": str(d), "polynomial": name,
                    "native_integer_factorization_degrees": [[e, 1]],
                    "primitive_coefficient_sha256": coefficient_hash,
                    "previous_finite_field_certificate_replayed": replayed,
                })
        assert native_count == 2 * EXPECTED[e]
        row = {
            "e": e,
            "candidate_count": len(dimensions),
            "expected_count": EXPECTED[e],
            "native_integer_factorizations_irreducible": native_count,
            "previous_certificate_coverage_exact": bool(old),
            "previous_certificates_replayed": replay_count,
            "previous_factorization_steps_replayed": replay_steps,
            "maximum_prime_in_previous_certificates": max_prime or None,
            "symbolic_coefficient_formula_verified": True,
            "seconds": round(time.perf_counter() - start, 3),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    output = {
        "scope": "All Table 1 candidates for e=3,...,7",
        "flint_version": flint.__version__,
        "method": "Complete exact integer polynomial factorization with fmpz_poly.factor",
        "rows": rows,
        "polynomials_verified": len(records),
        "all_irreducible": True,
        "seconds": round(time.perf_counter() - overall_start, 3),
        "records": records,
    }
    OUTPUT.write_text(json.dumps(output, indent=2))
    print("ALL 9170 POLYNOMIALS IRREDUCIBLE; JSON: " + str(OUTPUT), flush=True)


if __name__ == "__main__":
    main()
