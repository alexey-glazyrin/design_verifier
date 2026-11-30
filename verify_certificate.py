"""Exact verification of certificates of nonexistence of spherical 2e-designs with N = M(d,e) + s points in S^{d-1}
(the three-point semidefinite program of the paper, Definitions 6.6 and 6.8).  Requires Python >= 3.8 and numpy; all
checks are done in exact rational
arithmetic (fractions.Fraction).  Floating point is used in one place only: to PROPOSE a Cholesky factor whose remainder
is then checked exactly (function chol_psd).

    python verify_certificate.py certificates/sdp/cert_e2_d5_s2_D8.json.xz [more files ...]

Notation.  M(d,e) = C(d+e-1,e) + C(d+e-2,e-1);  P_l = Gegenbauer polynomial of S^{d-1} with P_l(1) = 1;
R_e = sum_{k<=e} h_k P_k (h_k = dimension of the harmonics of degree k);  P = -R_e / s;
g(u,v,t) = 1 + 2uvt - u^2 - v^2 - t^2;  h(u,v,t) = g(P(u), P(v), P(t)).
For a 2e-design X with N = M + s points, every inner product u of two distinct points satisfies |P(u)| <= 1, and
every triple of distinct points with inner products (u, v, t) satisfies g >= 0 and h >= 0, with h = 0 when s = 2.

A certificate consists of
  * f = sum_l f_l P_l with f_0 = 0 and f_l >= 0 for l > 2e;
  * symmetric matrices G_k, k = 0..D (one per three-point kernel block of degree D), whose principal block on the
    "active" rows {i : k + i = 0 or k + i > 2e} is given as L L^T (so it is positive semidefinite); with S_k the
    kernel matrix Y_k averaged over the six permutations of (u, v, t), they define the polynomials
    F(u,v,t) = sum_k <G_k, S_k(u,v,t)>,  F_pair(u) = F(u,u,1),  A = F(1,1,1);
  * Gram matrices of sums of squares proving the two polynomial identities
      -1 - f(u) - 3 F_pair(u) = q0(u) + (1 - P(u)^2) q1(u),
      -F(u,v,t) = Q0 + (1-P(u)^2) Qu + (1-P(v)^2) Qv + (1-P(t)^2) Qt + g Qg + h Qh
    (Qh is an arbitrary polynomial when s = 2 and a sum of squares when s >= 3).
Every Gram matrix is L L^T / den^2 with an integer matrix L, except those of q0 and Q0, which are
L L^T / den^2 + eps * diag(v_i^2) + Delta with a rational symmetric matrix Delta.
The verifier rebuilds all polynomials from scratch and checks, exactly:
  (1) the sign conditions on f and the vanishing of G_k outside the factor on active rows;
  (2) both identities, coefficient by coefficient;
  (3) positive semidefiniteness of the Gram matrices of q0 and Q0: either eps * diag(v_i^2) + Delta is diagonally
      dominant after scaling by diag(v) (Gershgorin), or the whole matrix equals R R^T + E with a dyadic R and an
      exactly computed, diagonally dominant E;
  (4) B < N, where B = 1 + A + sum_{l>=1} f_l.
Then no spherical 2e-design with N points exists in S^{d-1}: for such a design the three-point bound gives
N <= B (see the paper for the derivation).
"""
import itertools, json, lzma, gzip, math, sys, time
from fractions import Fraction as Fr
from math import comb

import numpy as np


class CertificateError(Exception):
    pass


def require(cond, msg="a check of the certificate failed"):
    if not cond:
        raise CertificateError(msg)


ZERO = (0, 0, 0)
ONE = {ZERO: Fr(1)}


# ----------------------------------------------------------------------------- exact sparse polynomials in (u, v, t): dictionaries {exponent triple: Fraction}
def padd(*polys):
    out = {}
    for p in polys:
        for e, c in p.items():
            out[e] = out.get(e, Fr(0)) + c
    return {e: c for e, c in out.items() if c}


def pscale(p, s):
    s = Fr(s)
    return {e: s * c for e, c in p.items() if s * c}


def pmul(a, b):
    out = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            e = (ea[0] + eb[0], ea[1] + eb[1], ea[2] + eb[2])
            out[e] = out.get(e, Fr(0)) + ca * cb
    return {e: c for e, c in out.items() if c}


def ppow(p, n):
    r = ONE
    for _ in range(n):
        r = pmul(r, p)
    return r


def var(i):
    e = [0, 0, 0]
    e[i] = 1
    return {tuple(e): Fr(1)}


U, V, T = var(0), var(1), var(2)


def univariate(coeffs, x):
    """sum_i coeffs[i] x^i for a variable polynomial x."""
    out = {}
    for i, c in enumerate(coeffs):
        if c:
            out = padd(out, pscale(ppow(x, i), c))
    return out


def permute_vars(p, perm):
    """Substitute variable j -> variable perm[j] (perm a permutation of (0,1,2))."""
    out = {}
    for e, c in p.items():
        ne = [0, 0, 0]
        for j in range(3):
            ne[perm[j]] += e[j]
        ne = tuple(ne)
        out[ne] = out.get(ne, Fr(0)) + c
    return {e: c for e, c in out.items() if c}


def monomials(nvar, deg):
    """All exponent 3-tuples in the first nvar variables of total degree <= deg (graded lex)."""
    out = []
    for total in range(deg + 1):
        for e in itertools.product(range(total + 1), repeat=nvar):
            if sum(e) == total:
                out.append(tuple(list(e) + [0] * (3 - nvar)))
    return out


def peval(p, pt):
    return sum(c * Fr(pt[0]) ** e[0] * Fr(pt[1]) ** e[1] * Fr(pt[2]) ** e[2] for e, c in p.items())


# ----------------------------------------------------------------------------- Gegenbauer polynomials
def gegenbauer_coeffs(n, lam):
    """Coefficient list (index = power of x) of C_n^{(lam)}(x); lam=0 means Chebyshev T_n
    (the normalised limit lam->0).  Exact Fractions."""
    lam = Fr(lam)
    if lam == 0:  # Chebyshev T_n
        prev, cur = [Fr(1)], [Fr(0), Fr(1)]
        if n == 0:
            return prev
        for m in range(2, n + 1):
            nxt = [Fr(0)] * (m + 1)
            for i, c in enumerate(cur):
                nxt[i + 1] += 2 * c
            for i, c in enumerate(prev):
                nxt[i] -= c
            prev, cur = cur, nxt
        return cur
    prev, cur = [Fr(1)], [Fr(0), 2 * lam]
    if n == 0:
        return prev
    for m in range(2, n + 1):
        a = 2 * (m + lam - 1) / m
        b = (m + 2 * lam - 2) / m
        nxt = [Fr(0)] * (m + 1)
        for i, c in enumerate(cur):
            nxt[i + 1] += a * c
        for i, c in enumerate(prev):
            nxt[i] -= b * c
        prev, cur = cur, nxt
    return cur


def gegenbauer_normalized(n, lam):
    c = gegenbauer_coeffs(n, lam)
    s = sum(c)
    return [x / s for x in c]


def legendre_d(ell, d):
    """P_ell^{(d)}(u): Gegenbauer polynomial for S^{d-1}, normalised P(1)=1 (as an exact poly in u)."""
    return univariate(gegenbauer_normalized(ell, Fr(d - 2, 2)), U)


def Q_poly(d, k):
    """Q_k(u,v,t) = ((1-u^2)(1-v^2))^{k/2} * Ghat_k^{(d-1)}( (t-uv)/sqrt((1-u^2)(1-v^2)) )
    with Ghat the normalised Gegenbauer polynomial of S^{d-2} (parameter (d-3)/2)."""
    coeffs = gegenbauer_normalized(k, Fr(d - 3, 2))
    zn = padd(T, pscale(pmul(U, V), -1))                       # t - uv
    ab = pmul(padd(ONE, pscale(pmul(U, U), -1)), padd(ONE, pscale(pmul(V, V), -1)))
    out = {}
    for j, c in enumerate(coeffs):
        if not c:
            continue
        require((k - j) % 2 == 0)
        out = padd(out, pscale(pmul(ppow(zn, j), ppow(ab, (k - j) // 2)), c))
    return out


# ----------------------------------------------------------------------------- three-point (Bachoc-Vallentin) kernels and the design relaxation
def Y_unsym(d, D, k):
    """Unsymmetrised BV matrix Y_k of S^{d-1}, entries as 3-var polys in (u,v,t)."""
    size = D - k + 1
    Qk = Q_poly(d, k)
    lam = Fr(d - 2, 2) + k
    radial = [univariate(gegenbauer_normalized(i, lam), U) for i in range(size)]
    radial_v = [permute_vars(r, (1, 0, 2)) for r in radial]
    return [[pmul(pmul(radial[i], radial_v[j]), Qk) for j in range(size)] for i in range(size)]


def restrict_pair(p):
    """p(u, v, t) -> p(u, u, 1), a polynomial in u."""
    out = {}
    for e, c in p.items():
        key = (e[0] + e[1], 0, 0)
        out[key] = out.get(key, Fr(0)) + c
    return {e: c for e, c in out.items() if c}


def design_data(d, e, s):
    """M(d,e), N = M + s, P = -R_e / s as a polynomial in u, in v and in t, the polynomials g and h, and
    w = 1 - P^2 in each of the three variables."""
    M = comb(d + e - 1, e) + comb(d + e - 2, e - 1)
    N = M + s
    Re = {}
    for k in range(e + 1):
        hk = comb(d + k - 1, k) - (comb(d + k - 3, k - 2) if k >= 2 else 0)
        Gk = univariate(gegenbauer_coeffs(k, Fr(d - 2, 2)), U)
        Re = padd(Re, pscale(Gk, Fr(hk) / sum(Gk.values())))
    require(peval(Re, (1, 0, 0)) == M)
    Pu = pscale(Re, Fr(-1, s))
    Pv, Pt = permute_vars(Pu, (1, 0, 2)), permute_vars(Pu, (2, 1, 0))
    g = padd(ONE, pscale(pmul(pmul(U, V), T), 2), pscale(pmul(U, U), -1), pscale(pmul(V, V), -1),
             pscale(pmul(T, T), -1))
    h = padd(ONE, pscale(pmul(pmul(Pu, Pv), Pt), 2), pscale(pmul(Pu, Pu), -1), pscale(pmul(Pv, Pv), -1),
             pscale(pmul(Pt, Pt), -1))
    w = {name: padd(ONE, pscale(pmul(Px, Px), -1)) for name, Px in (("u", Pu), ("v", Pv), ("t", Pt))}
    return dict(d=d, e=e, s=s, strength=2 * e, M=M, N=N, Pu=Pu, Pv=Pv, Pt=Pt, g=g, h=h, w=w)


def kernel_blocks(d, e, D, s):
    """For k = 0..D: the symmetrised kernel S_k (Y_k averaged over the six permutations of (u, v, t)), its
    restrictions S_k(u,u,1) and S_k(1,1,1), and the active rows {i : k + i = 0 or k + i > 2e}."""
    data = design_data(d, e, s)
    blocks = []
    for k in range(D + 1):
        Y = Y_unsym(d, D, k)
        n = len(Y)
        S = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if j < i:
                    S[i][j] = S[j][i]
                    continue
                tot = {}
                for perm in itertools.permutations(range(3)):
                    tot = padd(tot, permute_vars(Y[i][j], perm))
                S[i][j] = pscale(tot, Fr(1, 6))
        blocks.append(dict(k=k, size=n, active=[i for i in range(n) if k + i == 0 or k + i > 2 * e],
                           dist=S, pair=[[restrict_pair(S[i][j]) for j in range(n)] for i in range(n)],
                           one=[[sum(S[i][j].values()) for j in range(n)] for i in range(n)]))
    return data, blocks


# ----------------------------------------------------------------------------- exact reconstruction of the certificate
def affine_sub(p, c, r):
    """p(u,v,t) -> p(c + r s_u, c + r s_v, c + r s_t), exact."""
    lin = [padd({ZERO: c}, pscale(x, r)) for x in (U, V, T)]
    cache = [{0: ONE}, {0: ONE}, {0: ONE}]
    def pw(i, e):
        if e not in cache[i]:
            cache[i][e] = pmul(pw(i, e - 1), lin[i])
        return cache[i][e]
    out = {}
    for e, coef in p.items():
        term = pscale(pmul(pmul(pw(0, e[0]), pw(1, e[1])), pw(2, e[2])), coef)
        out = padd(out, term)
    return out


def gram_from_factor(L, den):
    L = [[int(x) for x in row] for row in np.asarray(L)]
    n = len(L)
    return [[Fr(sum(x * y for x, y in zip(L[i], L[j])), den * den) for j in range(n)] for i in range(n)]


def sos_from_gram(G, basis, multiplier=ONE):
    out = {}
    for i, bi in enumerate(basis):
        for j, bj in enumerate(basis):
            if G[i][j]:
                e = (bi[0] + bj[0], bi[1] + bj[1], bi[2] + bj[2])
                out[e] = out.get(e, Fr(0)) + G[i][j]
    out = {e: cc for e, cc in out.items() if cc}
    return pmul(out, multiplier) if multiplier is not ONE else out


def decode_delta(arr, n):
    return [[Fr(str(arr[i, j])) for j in range(n)] for i in range(n)]


def gershgorin_slack_weighted(eps, Dl, v):
    """eps*W + Dl is PSD (W = diag(v_i^2)) if D^{-1/2}(eps W + Dl)D^{-1/2} is diagonally dominant."""
    n = len(Dl)
    return min(eps + Dl[i][i] / (v[i] * v[i]) - sum(abs(Dl[i][j]) / (v[i] * v[j]) for j in range(n) if j != i)
               for i in range(n))


def assemble(cert, blocks):
    d, e, D, Dsos, s = (int(cert[k]) for k in ("d", "e", "D", "Dsos", "s"))
    den, N = int(cert["denominator"]), int(cert["N"])
    c, r, eps = Fr(str(cert["c"])), Fr(str(cert["r"])), Fr(str(cert["eps"]))
    data = design_data(d, e, s)
    require(N == data["N"])
    strength = data["strength"]
    sub = lambda p: affine_sub(p, c, r)
    deg = 2 * Dsos
    fnum = [int(x) for x in cert["f_numerator"]]
    require(fnum[0] == 0 and all(x >= 0 for x in fnum[strength + 1:]), "sign conditions on f")
    f = {}
    for l, x in enumerate(fnum):
        if x:
            f = padd(f, pscale(legendre_d(l, d), Fr(x, den)))
    Fdist, Fpair, A = {}, {}, Fr(0)
    for bi, blk in enumerate(blocks):
        n = blk["size"]
        free = cert[f"free_G{bi}_numerator"]
        Gm = [[Fr(int(free[i, j]), den) for j in range(n)] for i in range(n)]
        act = blk["active"]
        if act:
            Ga = gram_from_factor(cert[f"factor_G{bi}_active"], den)
            for x, gx in enumerate(act):
                for y, gy in enumerate(act):
                    require(free[gx, gy] == 0)
                    Gm[gx][gy] = Ga[x][y]
        for i in range(n):
            for j in range(n):
                if Gm[i][j]:
                    Fdist = padd(Fdist, pscale(blk["dist"][i][j], Gm[i][j]))
                    Fpair = padd(Fpair, pscale(blk["pair"][i][j], Gm[i][j]))
                    A += Gm[i][j] * blk["one"][i][j]
    fs, Fpair_s, Fdist_s = sub(f), sub(Fpair), sub(Fdist)
    w = {x: sub(data["w"][x]) for x in ("u", "v", "t")}          # 1 - P^2, of degree 2e
    target1 = padd({ZERO: Fr(-1)}, pscale(fs, -1), pscale(Fpair_s, -3))
    b1 = monomials(1, Dsos)
    v1 = [Fr(str(x)) for x in cert["padw_pair"]] if "padw_pair" in cert else [Fr(1)] * len(b1)
    G1 = gram_from_factor(cert["factor_pair_q0"], den)
    Dl1 = decode_delta(cert["delta_pair"], len(b1))
    for i in range(len(b1)):
        for j in range(len(b1)):
            G1[i][j] += Dl1[i][j] + (eps * v1[i] * v1[i] if i == j else 0)
    rep1 = sos_from_gram(G1, b1)
    rep1 = padd(rep1, sos_from_gram(gram_from_factor(cert["factor_pair_pm"], den), monomials(1, Dsos - e), w["u"]))
    E1 = padd(target1, pscale(rep1, -1))
    b3 = monomials(3, Dsos)
    v3 = [Fr(str(x)) for x in cert["padw_triple"]] if "padw_triple" in cert else [Fr(1)] * len(b3)
    eps3 = Fr(str(cert["eps_triple"])) if "eps_triple" in cert else eps
    G3 = gram_from_factor(cert["factor_triple_q0"], den)
    Dl3 = decode_delta(cert["delta_triple"], len(b3))
    for i in range(len(b3)):
        for j in range(len(b3)):
            G3[i][j] += Dl3[i][j] + (eps3 * v3[i] * v3[i] if i == j else 0)
    rep3 = sos_from_gram(G3, b3)
    for x in ("u", "v", "t"):
        rep3 = padd(rep3, sos_from_gram(gram_from_factor(cert[f"factor_triple_{x}_pm"], den), monomials(3, Dsos - e), w[x]))
    gs, hs = sub(data["g"]), sub(data["h"])
    rep3 = padd(rep3, sos_from_gram(gram_from_factor(cert["factor_gram_q"], den), monomials(3, (deg - 3) // 2), gs))
    hdeg = max(sum(m) for m in hs)
    if s >= 3:
        hnorm = Fr(str(cert["hnorm"]))
        rep3 = padd(rep3, sos_from_gram(gram_from_factor(cert["factor_gram_h"], den), monomials(3, (deg - hdeg) // 2), pscale(hs, 1 / hnorm)))
        qbasis = []
    else:
        qbasis = monomials(3, deg - hdeg) if deg >= hdeg else []
    qnum = [int(x) for x in cert["h_multiplier_numerator"]]
    require(len(qnum) == len(qbasis))
    if qbasis:
        rep3 = padd(rep3, pmul(hs, {m: Fr(x, den) for m, x in zip(qbasis, qnum) if x}))
    E3 = padd(pscale(Fdist_s, -1), pscale(rep3, -1))
    B = 1 + A + Fr(sum(fnum[1:]), den)
    return dict(E1=E1, E3=E3, Dl1=Dl1, Dl3=Dl3, eps=eps, eps3=eps3, A=A, B=B, N=N, d=d, D=D, Dsos=Dsos, v1=v1, v3=v3, s=s)


# ----------------------------------------------------------------------------- positive semidefiniteness by an approximate Cholesky factor with an exact remainder
def chol_psd(G, v, tag="", quiet=False):
    """G: n x n list of Fractions (symmetric), v: n positive Fractions.  Returns (proved, info)."""
    t0 = time.time(); n = len(G)
    require(all(G[i][j] == G[j][i] for i in range(n) for j in range(i)))
    S = [[G[i][j] / (v[i] * v[j]) for j in range(n)] for i in range(n)]
    Sf = np.array([[float(x) for x in row] for row in S])
    w = np.linalg.eigvalsh(Sf)
    info = dict(n=n, lmin=float(w[0]), lmax=float(w[-1]))
    if w[0] <= 0:
        if not quiet:
            print(f"{tag}: float lambda_min = {w[0]:.3e} <= 0 (lambda_max {w[-1]:.2e}): NOT proved", flush=True)
        return False, info
    proved = False
    for frac in (0.5, 0.25, 0.75, 0.1):
        delta = frac * float(w[0])
        try:
            R = np.linalg.cholesky(Sf - delta * np.eye(n))
        except np.linalg.LinAlgError:
            continue
        k = 60 - int(math.ceil(math.log2(float(np.abs(R).max()))))
        Ri = np.empty((n, n), dtype=object)
        for i in range(n):
            for j in range(n):
                Ri[i, j] = int(round(math.ldexp(float(R[i, j]), k)))
        P = Ri.dot(Ri.T)                                   # exact integers
        den = 4 ** k; slack = None
        for i in range(n):
            row = [S[i][j] - Fr(int(P[i, j]), den) for j in range(n)]
            sl = row[i] - sum(abs(x) for j, x in enumerate(row) if j != i)
            slack = sl if slack is None or sl < slack else slack
        info.update(delta=delta, k=k, slack=float(slack))
        if slack >= 0:
            proved = True; break
    if not quiet:
        print(f"{tag}: n={n} float lambda_min {w[0]:.3e}, lambda_max {w[-1]:.2e}; S = R R^T + E with R dyadic (2^-{info.get('k')}), "
              f"exact min_i [E_ii - sum|E_ij|] = {info.get('slack', float('nan')):.3e} -> {'PSD PROVED' if proved else 'NOT proved'} "
              f"[{time.time() - t0:.0f}s]", flush=True)
    return proved, info


def q0_grams(cert, asm):
    """exact fully assembled Gram matrices of q0 and Q0: L L^T / den^2 + eps W + Delta."""
    den = int(cert["denominator"]); Dsos = int(cert["Dsos"]); out = {}
    for name, key, eps, vw, nv in (("pair_q0", "delta_pair", asm["eps"], asm["v1"], 1),
                                   ("triple_q0", "delta_triple", asm["eps3"], asm["v3"], 3)):
        nb = len(monomials(nv, Dsos)); G = gram_from_factor(cert[f"factor_{name}"], den); Dl = decode_delta(cert[key], nb)
        for i in range(nb):
            for j in range(nb):
                G[i][j] += Dl[i][j] + (eps * vw[i] * vw[i] if i == j else 0)
        out[name] = (G, vw)
    return out


# ----------------------------------------------------------------------------- certificate files and verification
def load_certificate(path):
    """Read a certificate (JSON, optionally .xz or .gz compressed).  Integers are JSON integers of arbitrary size,
    rational numbers are strings accepted by fractions.Fraction ("p/q" or a decimal), arrays are
    {"shape": [...], "data": [flat list in row-major order]}."""
    opener = lzma.open if path.endswith(".xz") else gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf8") as fh:
        raw = json.load(fh)
    cert = {}
    for key, val in raw.items():
        if isinstance(val, dict):
            arr = np.empty(len(val["data"]), dtype=object)
            for i, x in enumerate(val["data"]):
                arr[i] = x
            cert[key] = arr.reshape(val["shape"])
        else:
            cert[key] = val
    return cert


def is_symmetric(Mx):
    return all(Mx[i][j] == Mx[j][i] for i in range(len(Mx)) for j in range(i))


def verify(cert, quiet=False):
    """Full exact verification.  Returns a dictionary with the keys ok, B, N, e, d, s, D, psd ('gershgorin' or
    'cholesky'); raises CertificateError when a structural check fails."""
    d, e, D, s = (int(cert[k]) for k in ("d", "e", "D", "s"))
    den = int(cert["denominator"])
    require(d >= 3 and e >= 1 and s >= 2 and D >= 0, "parameters out of range")
    require(den > 0, "denominator must be positive")
    require(Fr(str(cert["r"])) != 0, "the affine change of variable must be invertible")
    if s >= 3:
        require(Fr(str(cert["hnorm"])) > 0, "hnorm must be positive")
    data, blocks = kernel_blocks(d, e, D, s)
    asm = assemble(cert, blocks)
    N, B = asm["N"], asm["B"]
    require(N == comb(d + e - 1, e) + comb(d + e - 2, e - 1) + s, "N must be M(d,e) + s")
    require(all(x > 0 for x in asm["v1"]) and all(x > 0 for x in asm["v3"]), "pad weights must be positive")
    require(is_symmetric(asm["Dl1"]) and is_symmetric(asm["Dl3"]), "the corrections Delta must be symmetric")
    ident_ok = (not asm["E1"]) and (not asm["E3"])
    g1 = gershgorin_slack_weighted(asm["eps"], asm["Dl1"], asm["v1"])
    g3 = gershgorin_slack_weighted(asm["eps3"], asm["Dl3"], asm["v3"])
    if g1 >= 0 and g3 >= 0:
        psd, psd_ok = "gershgorin", True
    else:
        psd = "cholesky"
        psd_ok = all(chol_psd(G, vw, tag=f"   {name}", quiet=quiet)[0] for name, (G, vw) in q0_grams(cert, asm).items())
    ok = bool(ident_ok and psd_ok and B < N)
    if not quiet:
        print(f"   e={e} d={d} s={s} D={D}  N={N}  exact bound B = {float(B):.9f}  (N-B = {float(N - B):+.9f})")
        print(f"   identities exact: {ident_ok};  Gram matrices of q0, Q0 positive semidefinite ({psd}): {psd_ok};  B < N: {B < N}")
        print(f"   ==> {'VALID: no spherical ' + str(2 * e) + '-design with ' + str(N) + ' points in S^' + str(d - 1) if ok else 'INVALID'}", flush=True)
    return dict(ok=ok, B=B, N=N, e=e, d=d, s=s, D=D, psd=psd, identities=ident_ok)


if __name__ == "__main__":
    bad = 0
    for fn in sys.argv[1:]:
        t0 = time.time()
        print(f"==== {fn}", flush=True)
        try:
            res = verify(load_certificate(fn))
        except CertificateError as err:
            res = dict(ok=False); print(f"   INVALID: {err}")
        bad += not res["ok"]
        print(f"   [{time.time() - t0:.0f}s]", flush=True)
    print(f"{len(sys.argv) - 1 - bad} of {len(sys.argv) - 1} certificates valid")
    sys.exit(1 if bad else 0)
