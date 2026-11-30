"""Exact verification of the linear programming bounds used in Table 2 of the paper (Appendix B, Table 4).
Pure Python (fractions only); no floating point is used in the checks.

A certificate (JSON) contains e, d, the coefficients a_0, ..., a_L of a polynomial

    f = sum_l a_l P_l,      P_l = Gegenbauer polynomial of S^{d-1} normalised by P_l(1) = 1,

and the lower bound it proves.  The program checks
   (i)   a_0 > 0;
   (ii)  a_l <= 0 for every l > 2e;
   (iii) f > 0 on the whole interval [-1, 1] (positive at both endpoints, and no root in between by Sturm's
         theorem);
   (iv)  the recorded lower bound is the smallest integer that is at least f(1) / a_0.

Why this bounds the size N of a spherical 2e-design X in S^{d-1}: the sums of P_l(x.y) over all pairs (x, y) of
points of X vanish for 1 <= l <= 2e and are nonnegative for l > 2e, so by (ii)

    N f(1)  <=  sum_{x,y} f(x.y)  <=  a_0 N^2,

where the first inequality uses f >= 0 for the pairs x != y.  Hence N >= f(1) / a_0.

python verify_lp.py certificates/lp/lp_e3_d4.json [more files ...]"""
import sys, json
from fractions import Fraction as Fr
from math import comb, gcd


def gegen(L, d):
    P = [[Fr(1)], [Fr(0), Fr(1)]]
    for k in range(1, L):
        a = [Fr(0)] + [Fr(2 * k + d - 2) * c for c in P[k]]
        b = [Fr(k) * c for c in P[k - 1]] + [Fr(0), Fr(0)]
        P.append([(a[i] - b[i]) / Fr(k + d - 2) for i in range(k + 2)])
    return P[:L + 1]


def combo(coefs, P):
    out = [Fr(0)] * (max(len(p) for p in P[:len(coefs)]))
    for c, p in zip(coefs, P):
        for i, pc in enumerate(p):
            out[i] += c * pc
    return out


def pev(p, x):
    v = Fr(0)
    for c in reversed(p):
        v = v * x + c
    return v


def trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def primitive(p):
    """multiply by a positive rational so that the coefficients are coprime integers (signs unchanged)"""
    den = 1
    for c in p:
        den = den * c.denominator // gcd(den, c.denominator)
    ints = [int(c * den) for c in p]
    g = 0
    for c in ints:
        g = gcd(g, abs(c))
    return [Fr(c // g) for c in ints]


def prem(a, b):
    """remainder of a modulo b"""
    a = list(a)
    while len(a) >= len(b):
        if a[-1] != 0:
            c = a[-1] / b[-1]; sh = len(a) - len(b)
            for i, x in enumerate(b):
                a[sh + i] -= c * x
        a.pop()
    return trim(a)


def sturm(p):
    p = primitive(trim(p))
    dp = trim([i * c for i, c in enumerate(p)][1:])
    seq = [p, primitive(dp)]
    while True:
        r = prem(seq[-2], seq[-1])
        if not r:
            break
        seq.append(primitive([-c for c in r]))
    return seq


def changes(seq, x):
    signs = [v for v in (pev(p, x) for p in seq) if v != 0]
    return sum(1 for a, b in zip(signs, signs[1:]) if (a > 0) != (b > 0))


def positive_on(p, a, b):
    """p > 0 on [a, b]: positive at both endpoints and no root in (a, b]"""
    seq = sturm(p)
    return pev(p, a) > 0 and pev(p, b) > 0 and changes(seq, a) - changes(seq, b) == 0


def verify(cert):
    e, d = cert["e"], cert["d"]
    M = comb(d + e - 1, e) + comb(d + e - 2, e - 1)
    a = [Fr(str(x)) for x in cert["a"]]; L = len(a) - 1
    P = gegen(L, d)
    assert all(pev(p, Fr(1)) == 1 for p in P)
    f = combo(a, P)
    f1 = pev(f, Fr(1))
    assert f1 == sum(a)
    ok1 = a[0] > 0
    ok2 = all(c <= 0 for c in a[2 * e + 1:])
    ok3 = positive_on(f, Fr(-1), Fr(1))
    bound = None; ok4 = False
    if ok1:
        ratio = f1 / a[0]
        bound = -((-ratio.numerator) // ratio.denominator)          # smallest integer >= ratio
        ok4 = bound == cert["lower_bound"]
    ok = ok1 and ok2 and ok3 and ok4
    print(f"LPCHECK e={e} d={d} degree={L}: (i) a_0>0: {ok1}; (ii) a_l<=0 for l>{2 * e}: {ok2}; (iii) f>0 on [-1,1]: {ok3}; "
          f"(iv) f(1)/a_0 = {f1}/{a[0]}, so every {2 * e}-design in S^{d - 1} has at least {bound} points "
          f"(M = {M}, recorded bound {cert['lower_bound']}): {ok4}  -> {'VALID' if ok else 'INVALID'}")
    return ok


if __name__ == "__main__":
    res = [verify(json.load(open(fn))) for fn in sys.argv[1:]]
    print(f"{sum(res)} of {len(res)} certificates valid")
