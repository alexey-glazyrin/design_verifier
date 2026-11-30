"""Independent exact verification of the complete e=11 certificate.

Inputs are rebuilt with SymPy Gegenbauer polynomials.  Modular factorizations
are recomputed with SymPy's galoistools, not FLINT's factor routine.  Degree
subsets use sets instead of the original bit-shift recurrence.  All candidate
IDs are independently regenerated, then every candidate is replayed at all
primes without the original active-candidate optimization.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent / 'table1_python_deps'))
import json, math, time, hashlib, itertools, resource
from pathlib import Path
import numpy as np
import sympy as sp
from sympy.polys.galoistools import gf_factor, gf_mul, gf_pow, gf_normal
from sympy.polys.domains import ZZ

OUT=(Path(__file__).resolve().parent / 'e11_irreducibility_audit')
START=time.monotonic()
E=11
RADICES=(112,58,29,20)
BASES=(3,5,7,11)
MAX_EXP=(111,57,28,19)
FULL=31
N_EXPECTED=1883836
def emit(stage,**kwargs):
    print(json.dumps({'stage':stage,'seconds':round(time.monotonic()-START,3),**kwargs}),flush=True)

data=np.load(OUT/'certificate.npz',allow_pickle=False)
summary=json.loads((OUT/'summary.json').read_text())
saved_ids=data['candidate_ids']
assert len(saved_ids)==N_EXPECTED
assert np.all(saved_ids[1:]>saved_ids[:-1])
assert summary['exceptions']==[] and summary['exact_factorizations']==0
primes=[int(v) for v in data['primes']]
assert primes==summary['modular_primes']
assert all(sp.isprime(p) and p>E for p in primes)

# Derive allowable residues directly from exact integer binomial evaluations.
good_residues={r for r in range(16)
    if (math.comb(r+32+E-1,E)+math.comb(r+32+E-2,E-1)+1)%2==0}
assert good_residues=={2,6}
modpowers=[[pow(p,j,16) for j in range(a+1)] for p,a in zip(BASES,MAX_EXP)]
regenerated=[]
small=[]
for b in range(112):
    for c in range(58):
        for f in range(29):
            prefix=2*modpowers[0][b]*modpowers[1][c]*modpowers[2][f]%16
            idbase=((b*58+c)*29+f)*20
            for g in range(20):
                if prefix*modpowers[3][g]%16 not in good_residues: continue
                if b<3 and c<2 and f<2 and g<2:
                    dim=2*3**b*5**c*7**f*11**g
                    if dim<34:
                        small.append(dim)
                        continue
                regenerated.append(idbase+g)
regenerated=np.asarray(regenerated,dtype=np.uint32)
assert np.array_equal(regenerated,saved_ids)
assert sorted(small)==[2,6,18,22]

# Independent count using every divisor of the full C, including all 349
# possible exponents of 2. This checks the completeness of the v_2(d)=1 rule.
counts=[0]*16; counts[1]=1
for p,a in ((2,348),(3,111),(5,57),(7,28),(11,19)):
    nxt=[0]*16
    for r,v in enumerate(counts):
        for j in range(a+1): nxt[r*pow(p,j,16)%16]+=v
    counts=nxt
assert sum(counts)==349*112*58*29*20
assert sum(counts[r] for r in good_residues)-len(small)==N_EXPECTED
emit('candidate_set_independently_verified',candidate_count=N_EXPECTED)

# Independent symbolic input construction via GegenbauerC's defining family.
d,x=sp.symbols('d x')
poly=sp.Poly(sp.expand(math.factorial(E)*(
    sp.gegenbauer(E,d/2,x)+sp.gegenbauer(E-1,d/2,x))),x)
coeff_d=[sp.Poly(poly.nth(j),d,domain=ZZ).all_coeffs() for j in range(E+1)]
coeff_d=[[int(v) for v in cs] for cs in coeff_d]

def horner(cs,value,p):
    result=0
    for a in cs: result=(result*value+a)%p
    return result

def independent_mask(factors):
    degrees={0}
    for factor,multiplicity in factors:
        deg=len(factor)-1
        degrees={old+j*deg for old in degrees for j in range(multiplicity+1)
                 if old+j*deg<=E//2}
    return sum(1<<(k-1) for k in degrees if k)

gf_checks=0
degree_loss_checks=0
pattern_rows=[]
for p in primes:
    status=data[f'computed_{p}']
    p_mask=data[f'P_{p}']; q_mask=data[f'Q_{p}']
    assert len(status)==len(p_mask)==len(q_mask)==p
    assert set(int(v) for v in np.unique(status))<={0,1,2}
    for residue in range(p):
        if status[residue]==0:
            assert p_mask[residue]==q_mask[residue]==FULL
            continue
        cs=[horner(a,residue,p) for a in coeff_d]
        if status[residue]==2:
            assert cs[-1]==0 and p_mask[residue]==q_mask[residue]==FULL
            degree_loss_checks+=1
            continue
        assert cs[-1]!=0
        row={'prime':p,'residue':residue,'P_degrees':None,'Q_degrees':None}
        for name,sign,stored in [('P',1,p_mask),('Q',-1,q_mask)]:
            asc=cs.copy()
            asc[0]=(asc[0]+sign*math.factorial(E))%p
            dense=[ZZ(v) for v in reversed(asc)]
            unit,factors=gf_factor(dense,p,ZZ)
            assert sum((len(f)-1)*mult for f,mult in factors)==E
            product=[ZZ(unit)]
            for factor,multiplicity in factors:
                product=gf_mul(product,gf_pow(factor,multiplicity,p,ZZ),p,ZZ)
            assert product==gf_normal(dense,p,ZZ)
            mask=independent_mask(factors)
            assert mask==int(stored[residue]), (p,residue,name,mask,int(stored[residue]))
            row[name+'_degrees']=[(len(f)-1,int(mult)) for f,mult in factors]
            gf_checks+=1
        pattern_rows.append(row)
    if len(pattern_rows)%250<10:
        emit('sympy_factorization_progress',prime=p,factorizations=gf_checks)
assert gf_checks==summary['finite_field_factorizations']==4446
assert degree_loss_checks==summary['degree_loss_residues']==276
emit('all_modular_patterns_independently_verified',factorizations=gf_checks,degree_loss_checks=degree_loss_checks)

exp_arrays=tuple(a.astype(np.uint8) for a in np.unravel_index(saved_ids,RADICES))
currentP=np.full(N_EXPECTED,FULL,dtype=np.uint8)
currentQ=np.full(N_EXPECTED,FULL,dtype=np.uint8)
observedP=np.zeros(N_EXPECTED,dtype=np.uint16)
observedQ=np.zeros(N_EXPECTED,dtype=np.uint16)
replay=[]
for step,p in enumerate(primes,1):
    residues=np.full(N_EXPECTED,2,dtype=np.int64)
    for base,a,exps in zip(BASES,MAX_EXP,exp_arrays):
        powers=np.array([pow(base,j,p) for j in range(a+1)],dtype=np.int64)
        residues=residues*powers[exps]%p
    still_needed=(currentP|currentQ)!=0
    assert np.all(data[f'computed_{p}'][residues[still_needed]]!=0)
    currentP &= data[f'P_{p}'][residues]
    currentQ &= data[f'Q_{p}'][residues]
    observedP[(observedP==0)&(currentP==0)]=step
    observedQ[(observedQ==0)&(currentQ==0)]=step
    replay.append({'prime':p,'remaining_P':int(np.count_nonzero(currentP)),
                   'remaining_Q':int(np.count_nonzero(currentQ))})
assert not np.any(currentP) and not np.any(currentQ)
assert np.array_equal(currentP,data['remaining_mask_P'])
assert np.array_equal(currentQ,data['remaining_mask_Q'])
assert np.array_equal(observedP,data['certification_step_P'])
assert np.array_equal(observedQ,data['certification_step_Q'])
main_history=json.loads((OUT/'history.json').read_text())
assert len(main_history)==len(replay)
for original,independent in zip(main_history,replay):
    for key in independent: assert original[key]==independent[key]

import gzip
with gzip.open(OUT/'independent_sympy_patterns.json.gz','wt') as f:
    json.dump(pattern_rows,f)
result={'e':E,'verified':True,'candidate_count':N_EXPECTED,
 'candidate_set_regeneration':'independent nested exponent loops, exact binomial residue table, and full-divisor residue DP',
 'input_polynomials':'SymPy Gegenbauer polynomials, independently expanded over ZZ[d]',
 'independent_modular_factorizations':gf_checks,'degree_loss_checks':degree_loss_checks,
 'modular_algorithm':'sympy.polys.galoistools.gf_factor; every factorization multiplied back',
 'degree_subset_method':'Python sets with multiplicities',
 'full_candidate_replay':True,'P_step_array_identical':True,'Q_step_array_identical':True,
 'P_certified':N_EXPECTED,'Q_certified':N_EXPECTED,
 'exceptions':[],'unresolved':0,'prime_count':len(primes),'maximum_prime':max(primes),
 'certificate_sha256':hashlib.sha256((OUT/'certificate.npz').read_bytes()).hexdigest(),
 'seconds':round(time.monotonic()-START,3),
 'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
(OUT/'independent_verification.json').write_text(json.dumps(result,indent=2))
(OUT/'independent_replay.json').write_text(json.dumps(replay,indent=2))
emit('done',result=result)
