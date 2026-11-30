"""Independent check of every stored S_12 irreducibility certificate.

Rebuilds the coefficients with SymPy Gegenbauer polynomials, verifies every
finite-field factor by the Frobenius/gcd irreducibility criterion, regenerates
the candidate exponent IDs independently, and replays every proof.
"""
import itertools
import json
import math
from pathlib import Path
import sys
import time

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'table1_python_deps'))
import numpy as np
import sympy as sp
from flint import nmod_poly

OUT=BASE/'irreducibility_e12'
NODD=141*62*31*35
E=12
FULL=sum(1<<k for k in range(1,7))


def regenerate_candidates():
    tail=np.arange(62*31*35,dtype=np.uint32)
    c=tail//(31*35);f=(tail//35)%31;g=tail%35
    odd_tail=(np.array([pow(5,j,16) for j in range(62)],dtype=np.uint32)[c]
              *np.array([pow(7,j,16) for j in range(31)],dtype=np.uint32)[f]
              *np.array([pow(11,j,16) for j in range(35)],dtype=np.uint32)[g])%16
    excluded=[]
    bounds=[int(math.log(36,p)) for p in (2,3,5,7,11)]
    # Exact finite loops, with a final integer comparison to the cutoff.
    for a,b,c0,f0,g0 in itertools.product(*(range(v+2) for v in bounds)):
        dim=2**a*3**b*5**c0*7**f0*11**g0
        if dim<=36 and (math.comb(dim+11,12)+math.comb(dim+10,11)+1)%2==0:
            excluded.append(a*NODD+(((b*62+c0)*31+f0)*35+g0))
    excluded=np.array(sorted(excluded),dtype=np.uint32)
    parts=[]
    for a in (0,1,2):
        for b in range(141):
            r=(pow(2,a,16)*pow(3,b,16)*odd_tail)%16
            # Independent binary criterion for the two original binomials.
            valid=(((r+11)&12)==12) ^ (((r+10)&11)==11)
            block=a*NODD+b*(62*31*35)+tail[valid]
            parts.append(block[~np.isin(block,excluded)])
    # a>=4 gives d=0 mod16; a=3 gives d=8 mod16. Both fail parity.
    for r in (0,8):
        assert (math.comb(r+11,12)+math.comb(r+10,11)+1)%2==1
    return np.concatenate(parts),excluded


def residue_from_id(ids,p):
    exponents=[ids//NODD,(ids//(62*31*35))%141,
               (ids//(31*35))%62,(ids//35)%31,ids%35]
    result=np.ones(len(ids),dtype=np.uint64)
    for prime,bound,exp in zip((2,3,5,7,11),(2,140,61,30,34),exponents):
        powers=np.array([pow(prime,k,p) for k in range(bound+1)],dtype=np.uint64)
        result=(result*powers[exp])%p
    return result.astype(np.int64)


def main():
    started=time.perf_counter()
    summary=json.loads((OUT/'summary.json').read_text())
    archive=np.load(OUT/'modular_certificates.npz')
    ids=archive['candidate_ids']
    target_p=archive['P_final_prime'];target_q=archive['Q_final_prime']
    regenerated,excluded=regenerate_candidates()
    assert np.array_equal(ids,regenerated)
    assert len(ids)==9485092
    assert sorted(excluded.tolist())==sorted(summary['excluded_small_dimension_ids'])
    del regenerated

    d,x=sp.symbols('d x')
    source=sp.Poly(sp.factorial(E)*(sp.gegenbauer(E,d/2,x)+
                                   sp.gegenbauer(E-1,d/2,x)),x)
    coefficient_arrays=[[int(v) for v in sp.Poly(source.nth(k),d).all_coeffs()]
                        for k in range(E+1)]

    def source_coefficients(residue,sign,p):
        cs=[]
        for values in coefficient_arrays:
            value=0
            for c in values:
                value=(value*residue+c)%p
            cs.append(value)
        cs[0]=(cs[0]+sign*math.factorial(E))%p
        return cs

    factor_checks={}

    def irreducible_factor(coefficients,p):
        key=(p,tuple(coefficients))
        if key in factor_checks:
            return factor_checks[key]
        f=nmod_poly(coefficients,p)
        degree=int(f.degree())
        assert degree>=1 and int(f.leading_coefficient())==1
        if degree==1:
            factor_checks[key]=True
            return True
        z=nmod_poly([0,1],p)
        powers=[z]
        for j in range(degree):
            powers.append(powers[-1].pow_mod(p,f))
        assert powers[-1]==z
        for q in sp.factorint(degree):
            assert (powers[degree//int(q)]-z).gcd(f).degree()==0
        factor_checks[key]=True
        return True

    tables={p:{1:np.full(p,FULL,dtype=np.uint8),
               -1:np.full(p,FULL,dtype=np.uint8)} for p in summary['primes']}
    records=json.loads((OUT/'modular_factorizations.json').read_text())
    seen=set();factorizations_checked=0;dropped=0
    for record in records:
        p,r,sign=record['p'],record['residue'],record['sign']
        assert sp.isprime(p)
        assert (p,r,sign) not in seen
        seen.add((p,r,sign))
        coefficients=source_coefficients(r,sign,p)
        if record['degree_drop']:
            assert coefficients[-1]==0 and record['mask']==FULL
            dropped+=1
            continue
        assert coefficients[-1]!=0
        product=nmod_poly([record['unit']],p)
        sums={0};degrees=[]
        for factor in record['factors']:
            assert irreducible_factor(factor['coefficients'],p)
            f=nmod_poly(factor['coefficients'],p)
            multiplicity=factor['multiplicity']
            assert multiplicity>=1
            product*=f**multiplicity
            for j in range(multiplicity):
                degree=int(f.degree());degrees.append(degree)
                sums |= {k+degree for k in sums}
        assert product==nmod_poly(coefficients,p)
        assert sum(degrees)==E
        mask=sum(1<<k for k in sums if 1<=k<=E//2)
        assert mask==record['mask']
        tables[p][sign][r]=mask
        factorizations_checked+=1
    assert len(seen)==2*sum(summary['primes'])
    print(json.dumps({'stage':'all modular factors independently verified',
                      'factorizations':factorizations_checked,
                      'distinct_irreducible_factors':len(factor_checks),
                      'seconds':round(time.perf_counter()-started,2)}),flush=True)

    active=np.arange(len(ids),dtype=np.uint32)
    pmask=np.full(len(ids),FULL,dtype=np.uint8)
    qmask=pmask.copy();proved_p=0;proved_q=0
    for p in summary['primes']:
        r=residue_from_id(ids[active],p)
        nextp=pmask & tables[p][1][r]
        nextq=qmask & tables[p][-1][r]
        finishp=(pmask!=0)&(nextp==0)
        finishq=(qmask!=0)&(nextq==0)
        assert np.all(target_p[active[finishp]]==p)
        assert np.all(target_q[active[finishq]]==p)
        proved_p+=int(np.count_nonzero(finishp))
        proved_q+=int(np.count_nonzero(finishq))
        remain=(nextp!=0)|(nextq!=0)
        active=active[remain];pmask=nextp[remain];qmask=nextq[remain]
    assert len(active)==0 and proved_p==proved_q==9485092
    assert np.all(target_p>0) and np.all(target_q>0)
    result={'e':E,'candidate_count':len(ids),'P_proofs_checked':proved_p,
            'Q_proofs_checked':proved_q,'total_proofs_checked':proved_p+proved_q,
            'candidate_ids_independently_regenerated':True,
            'coefficients_generated_from_sympy_gegenbauer':True,
            'modular_factorizations_checked':factorizations_checked,
            'modular_degree_drops_checked':dropped,
            'distinct_factors_checked_by_frobenius_gcd':len(factor_checks),
            'all_products_and_subset_sum_masks_verified':True,
            'all_recorded_certifying_primes_reproduced':True,
            'unresolved':0,'seconds':round(time.perf_counter()-started,3)}
    (OUT/'independent_check.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
