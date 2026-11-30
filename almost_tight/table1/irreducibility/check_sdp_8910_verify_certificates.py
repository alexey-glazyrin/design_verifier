"""Independent checker for the cached e=8,9,10 irreducibility certificates.

This checker builds coefficients symbolically with SymPy's Gegenbauer
function, factors every used finite-field reduction with SymPy (not FLINT),
and checks set intersections (not the generator's bit-mask routine).
It also proves coverage by checking each distinct dimension's eligibility
and independently counting eligible divisors by residue dynamic programming.
"""

import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'table1_python_deps'))
import sympy as sp
from sympy.polys.galoistools import gf_factor
from sympy.polys.domains import ZZ
from check_structure_table1_candidates_v2 import residue_dp, is_divisor_from_factors, parity_binomial


def main(e):
    start = time.perf_counter()
    prefix = BASE / f'check_sdp_cached_irreducibility_e{e}'
    summary = json.loads(Path(str(prefix) + '_summary.json').read_text())
    factors = {int(p): exponent for p, exponent in summary['C_factorization'].items()}
    C = math.prod(p ** exponent for p, exponent in factors.items())
    cache = json.loads(Path(str(prefix) + '_modular_cache.json').read_text())
    by_key = {(a['p'], a['d_residue'], a['sign']): a for a in cache}
    assert len(by_key) == len(cache)
    d, x = sp.symbols('d x')
    base = sp.Poly(math.factorial(e) * (sp.gegenbauer(e, d / 2, x) +
                                      sp.gegenbauer(e - 1, d / 2, x)), x)
    symbolic_coefficients = [sp.Poly(c, d) for c in base.all_coeffs()]
    # Check every coefficient of the generator's polynomial identity in Q[d,x].
    recipe_expression = sum(scalar * sp.prod(d + 2 * j for j in range(length)) * x ** power
                            for power, length, scalar in summary['coefficient_recipe'])
    assert sp.Poly(recipe_expression - base.as_expr(), d, x).is_zero
    checked = {}

    def independent_allowed(p, residue, sign):
        key = (p, residue, sign)
        if key in checked:
            return checked[key]
        assert sp.isprime(p)
        coefficients = [int(c.eval(residue)) % p for c in symbolic_coefficients]
        coefficients[-1] = (coefficients[-1] + sign * math.factorial(e)) % p
        assert coefficients[0] != 0
        _, factored = gf_factor(coefficients, p, ZZ)
        degrees = sorted(len(poly) - 1 for poly, multiplicity in factored
                         for _ in range(multiplicity))
        assert degrees == by_key[key]['factor_degrees']
        possible = {0}
        for degree in degrees:
            possible |= {v + degree for v in possible}
        allowed = possible & set(range(1, e // 2 + 1))
        assert sum(1 << v for v in allowed) == by_key[key]['mask']
        checked[key] = allowed
        return allowed

    digest = hashlib.sha256()
    previous = 0
    count = 0
    with gzip.open(Path(str(prefix) + '_certificates.jsonl.gz'), 'rt', encoding='utf-8') as file:
        for line in file:
            digest.update(line.encode())
            entry = json.loads(line)
            dimension = int(entry['d'])
            assert dimension > previous
            assert dimension >= 3 * e + 1
            assert C % dimension == 0
            assert parity_binomial(dimension, e)
            previous = dimension
            for label, sign in (('P', 1), ('Q', -1)):
                allowed = set(range(1, e // 2 + 1))
                assert entry[label] == sorted(set(entry[label]))
                for prime in entry[label]:
                    allowed &= independent_allowed(prime, dimension % prime, sign)
                assert not allowed
            count += 1
    assert digest.hexdigest() == summary['certificate_uncompressed_sha256']
    period = 1 << e.bit_length()
    distribution = residue_dp(factors, period)
    allowed_residues = [r for r in range(period) if parity_binomial(r, e)]
    excluded = sum(is_divisor_from_factors(dimension, factors) and parity_binomial(dimension, e)
                   for dimension in range(1, 3 * e + 1))
    independently_counted = sum(distribution[r] for r in allowed_residues) - excluded
    assert count == independently_counted == summary['candidate_count']
    result = {'e': e, 'dimensions_verified': count, 'polynomials_verified': 2 * count,
              'independent_modular_factorizations': len(checked),
              'all_coefficients_symbolically_checked': True,
              'complete_candidate_coverage_verified_by_residue_dp': True,
              'certificate_digest_matches': True, 'all_checks_passed': True,
              'seconds': round(time.perf_counter() - start, 3)}
    Path(str(prefix) + '_independent_check.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    for e in map(int, sys.argv[1:] or ('8', '9', '10')):
        main(e)
