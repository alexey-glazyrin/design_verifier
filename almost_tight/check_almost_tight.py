#!/usr/bin/env python3
"""
Computations behind the classification of almost tight spherical 2e-designs
for 3 <= e <= 12 (sizes M(d,e)+1), redone with exact integer arithmetic.
Only the Python standard library is used.

Notation of the paper.  G_k = Gegenbauer polynomial of S^{d-1} with
G_k(1) = dim Harm_k,   R_e = G_0 + ... + G_e = C_e^{(d/2)} + C_{e-1}^{(d/2)},
P_e = R_e + 1,  Q_e = R_e - 1,
|X_1| = (binom(d+e-1,e) + binom(d+e-2,e-1) + 1)/2,
h(x)  = sum_i (x^i)_0 q_i(x),  where sum_i q_i(a) x^i = (R_e(x)-R_e(a))/(x-a)
        and (x^i)_0 is the coefficient of G_0 in x^i,
g(x)  = |X_1| h(x) - m R_e'(x).

For every e the script does the following.

 Step 1.  Computes Res_x(P_e, g) as a polynomial in d and m (evaluation of the
          Sylvester determinant at integer points and interpolation, with
          extra points as a check), verifies that it equals d^2 H_e(d,m) with
          H_e(0,m) = c_e a nonzero constant, and computes
          L_e = least positive integer with L_e H_e in Z[d,m],  C_e = L_e c_e.
 Step 2.  Counts S_e = { d >= 3e+1 : d | C_e, |X_1| is an integer }.
 Step 3.  Proves, for every d in S_e, that P_e and Q_e are irreducible over Q.
 Step 4.  For 3 <= d <= 3e with |X_1| an integer, proves that P_e and Q_e are
          both irreducible, or else that one of them is irreducible and the
          divisibility condition of the lemma fails
          (P_e irreducible => e | |X_1|-1,  Q_e irreducible => e | |X_2|).

Irreducibility proofs.  K = e! 2^e clears the denominators of P_e and Q_e, and
K P_e has coefficients in Z[d].  For a prime p > e not dividing the leading
coefficient, a factor of degree k over Q gives a factor of degree k modulo p,
so k is a sum of some of the degrees of the irreducible factors modulo p.
If the sets of such sums, taken over several primes, have only 0 and e in
common, the polynomial is irreducible.  The factor degrees modulo p depend
only on d mod p, so they are tabulated once for each prime.

Usage:   python check_almost_tight.py [e ...]        (default: 3 4 ... 12)
"""
import sys
import time
from fractions import Fraction as Fr
from itertools import product
from math import comb, factorial, gcd, lcm

# Values of C_e (prime exponents) and |S_e| obtained with this script; a run
# compares its results with them.
TABLE = {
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


def require(cond, msg):
    if not cond:
        raise SystemExit("CHECK FAILED: " + msg)


# ---------------------------------------------------------------------------
# The polynomials
# ---------------------------------------------------------------------------
def R_coeffs(e, d):
    """Coefficients (low to high) of R_e = C_e^{(d/2)} + C_{e-1}^{(d/2)}."""
    co = [Fr(0)] * (e + 1)
    for n in (e, e - 1):
        for j in range(n // 2 + 1):
            num = 1
            for i in range(n - j):
                num *= d + 2 * i
            co[n - 2 * j] += Fr((-1) ** j * num,
                                factorial(j) * factorial(n - 2 * j) * 2 ** j)
    return co


def R_coeffs_recurrence(e, d):
    """The same polynomial from the three-term recurrence (d >= 3); a check."""
    lam = Fr(d - 2, 2)
    C = [[Fr(1)], [Fr(0), 2 * lam]]
    for k in range(2, e + 1):
        a = [Fr(0)] + [2 * (k + lam - 1) * c for c in C[k - 1]]
        b = C[k - 2] + [Fr(0)] * (len(a) - len(C[k - 2]))
        C.append([(x - (k + 2 * lam - 2) * y) / k for x, y in zip(a, b)])
    co = [Fr(0)] * (e + 1)
    for k in range(e + 1):
        for i, c in enumerate(C[k]):
            co[i] += (k + lam) / lam * c
    return co


def moment(i, d):
    """(x^i)_0: the coefficient of G_0 in x^i."""
    if i % 2:
        return Fr(0)
    v = Fr(1)
    for l in range(1, i // 2 + 1):
        v *= Fr(2 * l - 1, d + 2 * l - 2)
    return v


def h_coeffs(e, d, r):
    """Coefficients of h, from the definition."""
    h = [Fr(0)] * e
    for i in range(e):
        mu = moment(i, d)
        if mu:
            for j in range(e - i):
                h[e - 1 - i - j] += mu * r[e - j]
    return h


def h_coeffs_paper(e, d):
    """Coefficients of h from the closed formula of the paper (l_{2i}, c_r)."""
    t, eps = divmod(e, 2)

    def prod(lo, hi):          # (d+lo)(d+lo+2)...(d+hi), empty product = 1
        v = 1
        for a in range(lo, hi + 1, 2):
            v *= d + a
        return v

    c = {}
    for j in range(t + 1):
        c[e - 2 * j] = Fr((-1) ** j * prod(2 * t, 2 * e - 2 * j - 2),
                          factorial(j) * factorial(e - 2 * j) * 2 ** j)
    for j in range(t + eps):
        c[e - 1 - 2 * j] = Fr((-1) ** j * prod(2 * t, 2 * e - 2 * j - 4),
                              factorial(j) * factorial(e - 1 - 2 * j) * 2 ** j)

    def ell(two_i):
        df = 1
        for a in range(1, two_i, 2):
            df *= a
        return df * prod(two_i, 2 * t - 2)

    h = []
    for k in range(e):
        s = Fr(0)
        for j in range(e - k):
            if (e - 1 - k - j) % 2 == 0:
                s += ell(e - 1 - j - k) * c[e - j]
        h.append(s)
    return h


def size_X1(e, d):
    """|X_1| as a polynomial in d: (N(d,e)+1)/2."""
    num = d + 2 * e - 1
    for i in range(e - 1):
        num *= d + i
    return (Fr(num, factorial(e)) + 1) / 2


def self_test(e):
    for d in range(3, 12):
        r = R_coeffs(e, d)
        require(r == R_coeffs_recurrence(e, d), "R_e formula versus recurrence")
        require(sum(r) == comb(d + e - 1, e) + comb(d + e - 2, e - 1), "R_e(1)")
        require(size_X1(e, d) ==
                Fr(comb(d + e - 1, e) + comb(d + e - 2, e - 1) + 1, 2), "|X_1|")
        require(h_coeffs(e, d, r) == h_coeffs_paper(e, d), "formula for h")
        # quotient formula: (x-a) sum_i q_i(a) x^i = R(x) - R(a)
        a = Fr(3, 7)
        q = [sum(r[e - j] * a ** (e - 1 - i - j) for j in range(e - i))
             for i in range(e)]
        lhs = [Fr(0)] * (e + 1)
        for i, c in enumerate(q):
            lhs[i + 1] += c
            lhs[i] -= a * c
        rhs = r[:]
        rhs[0] -= sum(c * a ** k for k, c in enumerate(r))
        require(lhs == rhs, "quotient formula")


# ---------------------------------------------------------------------------
# Step 1: the resultant
# ---------------------------------------------------------------------------
def det_bareiss(M):
    n = len(M)
    sign, prev = 1, 1
    for k in range(n - 1):
        if M[k][k] == 0:
            for i in range(k + 1, n):
                if M[i][k] != 0:
                    M[k], M[i] = M[i], M[k]
                    sign = -sign
                    break
            else:
                return 0
        pk, rowk = M[k][k], M[k]
        for i in range(k + 1, n):
            rowi = M[i]
            c = rowi[k]
            if c:
                for j in range(k + 1, n):
                    rowi[j] = (rowi[j] * pk - c * rowk[j]) // prev
            else:
                for j in range(k + 1, n):
                    rowi[j] = rowi[j] * pk // prev
        prev = pk
    return sign * M[n - 1][n - 1]


def sylvester(P, g):
    """Sylvester matrix of P (degree e) and g (formal degree e-1), integers."""
    e = len(P) - 1
    n = 2 * e - 1
    Ph, gh = P[::-1], g[::-1]
    M = []
    for i in range(e - 1):
        M.append([0] * i + Ph + [0] * (n - i - e - 1))
    for i in range(e):
        M.append([0] * i + gh + [0] * (n - i - e))
    return M


def to_int(v):
    require(v.denominator == 1, "integrality of scaled coefficients")
    return v.numerator


class Resultant:
    """S * Res_x(P_e, g) at integer points, S = K^(e-1) (2K)^e, K = e! 2^e."""

    def __init__(self, e):
        self.e = e
        self.K = factorial(e) * 2 ** e
        self.S = self.K ** (e - 1) * (2 * self.K) ** e
        self.cache = {}

    def data(self, d):
        if d not in self.cache:
            e, K = self.e, self.K
            r = R_coeffs(e, d)
            P = [to_int(K * c) for c in r]
            P[0] += K
            X1 = size_X1(e, d)
            A = [to_int(2 * K * X1 * c) for c in h_coeffs(e, d, r)]
            B = [to_int(2 * K * (k + 1) * r[k + 1]) for k in range(e)]
            self.cache = {d: (P, A, B)}
        return self.cache[d]

    def value(self, d, m):
        P, A, B = self.data(d)
        return det_bareiss(sylvester(P, [a - m * b for a, b in zip(A, B)]))


def newton_to_monomial(vals, x0):
    """vals[i] = f(x0+i) (integers).  Returns integer coefficients (low to
    high) of T*f, T = (n-1)!, n = len(vals)."""
    n = len(vals)
    diffs, cur = [], list(vals)
    for k in range(n):
        diffs.append(cur[0])
        cur = [cur[i + 1] - cur[i] for i in range(len(cur) - 1)]
    T = factorial(n - 1)
    b = [diffs[k] * (T // factorial(k)) for k in range(n)]
    poly = [b[n - 1]]
    for k in range(n - 2, -1, -1):          # poly = poly*(x - (x0+k)) + b_k
        node = x0 + k
        new = [0] * (len(poly) + 1)
        for i, c in enumerate(poly):
            new[i + 1] += c
            new[i] -= node * c
        new[0] += b[k]
        poly = new
    return poly, T


def resultant_coefficients(e):
    """coef[i][k] = coefficient of d^i m^k in Res_x(P_e, g) (exact rationals);
    also returns the number of extra evaluation points used as a check."""
    res = Resultant(e)
    deg_d = 3 * e * e - e                   # bound for the degree in d
    nd = deg_d + 1
    ms = list(range(e + 1))                 # degree in m is at most e
    extra_d = [nd + 1, nd + 2, nd + 3]
    extra_m = [e + 1, -7]
    vals = {m: [] for m in ms}
    checks = []
    for d in list(range(1, nd + 1)) + extra_d:
        for m in ms:
            v = res.value(d, m)
            if d <= nd:
                vals[m].append(v)
            else:
                checks.append((d, m, v))
        if d in extra_d or d in (5, 17):
            for m in extra_m:
                checks.append((d, m, res.value(d, m)))
    # interpolation in d for every m, then in m for every power of d
    T = factorial(nd - 1)
    polys = {m: newton_to_monomial(vals[m], 1)[0] for m in ms}
    scale = T * res.S
    coef = []                               # coef[i][k]: coefficient of d^i m^k
    for i in range(nd):
        pm, Tm = newton_to_monomial([polys[m][i] for m in ms], 0)
        coef.append([Fr(c, Tm * scale) for c in pm])
    for d, m, v in checks:
        s = Fr(0)
        for i in range(nd - 1, -1, -1):
            ci = Fr(0)
            for k in range(e, -1, -1):
                ci = ci * m + coef[i][k]
            s = s * d + ci
        require(s * res.S == v, "interpolation check at (d,m)=(%d,%d)" % (d, m))
    return coef, len(checks)


def step1(e, log):
    t0 = time.time()
    coef, nchecks = resultant_coefficients(e)
    nd = len(coef)
    require(all(c == 0 for i in (0, 1) for c in coef[i]), "d^2 divides Res")
    require(all(c == 0 for c in coef[2][1:]), "H_e(0,m) is independent of m")
    c_e = coef[2][0]
    require(c_e != 0, "c_e is nonzero")
    require(abs(c_e) == Fr(2 ** (e * e - 2), e ** (e + 2)),
            "c_e = 2^(e^2-2) / e^(e+2) up to sign")
    L = 1
    top_d = top_m = 0
    for i in range(2, nd):
        for k, c in enumerate(coef[i]):
            if c:
                L = lcm(L, c.denominator)
                top_d, top_m = max(top_d, i), max(top_m, k)
    C = L * c_e
    require(C.denominator == 1, "C_e is an integer")
    C = abs(C.numerator)
    content = 0                             # gcd of the coefficients of L_e H_e
    for i in range(2, nd):
        for c in coef[i]:
            content = gcd(content, (L * c).numerator)
    log("  step 1: Res = d^2 H_e, degree of Res %d in d and %d in m; "
        "%d extra evaluation points agree   [%.0fs]"
        % (top_d, top_m, nchecks, time.time() - t0))
    log("          c_e = %s 2^%d / %d^%d,  L_e = %s"
        % ("-" if c_e < 0 else "+", e * e - 2, e, e + 2, fmt_factors(factorize(L))))
    require(content == 1, "L_e H_e is primitive")
    return C


def factorize(n):
    f = {}
    for p in range(2, 1000):
        while n % p == 0:
            f[p] = f.get(p, 0) + 1
            n //= p
    require(n == 1, "the number factors over primes below 1000")
    return f


def fmt_factors(f):
    return " ".join("%d^%d" % (p, k) for p, k in sorted(f.items())) or "1"


# ---------------------------------------------------------------------------
# Factor degrees modulo p
# ---------------------------------------------------------------------------
def trim(a):
    while a and a[-1] == 0:
        a.pop()
    return a


def poly_rem(a, f, p):
    """a mod f over F_p; f monic."""
    a = a[:]
    n = len(f) - 1
    for i in range(len(a) - 1, n - 1, -1):
        c = a[i]
        if c:
            for j in range(n):
                a[i - n + j] = (a[i - n + j] - c * f[j]) % p
    del a[n:]
    return trim(a)


def poly_mulmod(a, b, f, p):
    if not a or not b:
        return []
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                c[i + j] += x * y
    return poly_rem([v % p for v in c], f, p)


def monic(a, p):
    inv = pow(a[-1], -1, p)
    return [v * inv % p for v in a]


def poly_gcd(a, b, p):
    a, b = trim(a[:]), trim(b[:])
    while b:
        b = monic(b, p)
        a, b = b, poly_rem(a, b, p)
    return monic(a, p) if a else []


def poly_div(a, f, p):
    """Exact quotient a / f over F_p; f monic."""
    a = a[:]
    n = len(f) - 1
    q = [0] * (len(a) - n)
    for i in range(len(a) - 1, n - 1, -1):
        c = a[i]
        q[i - n] = c
        if c:
            for j in range(n + 1):
                a[i - n + j] = (a[i - n + j] - c * f[j]) % p
    require(not trim(a), "exact division")
    return q


def poly_pow(h, n, f, p):
    result, base = [1], h
    while n:
        if n & 1:
            result = poly_mulmod(result, base, f, p)
        n >>= 1
        if n:
            base = poly_mulmod(base, base, f, p)
    return result


def factor_degrees(f, p):
    """Degrees of the irreducible factors of f over F_p (leading coefficient
    nonzero), or None if f is not squarefree."""
    f = monic(f, p)
    der = trim([(i * c) % p for i, c in enumerate(f)][1:])
    if len(poly_gcd(f, der, p)) > 1:
        return None
    degs = []
    h = poly_rem([0, 1], f, p)
    k = 0
    while len(f) - 1 >= 2 * (k + 1):
        k += 1
        h = poly_pow(h, p, f, p)
        hx = h + [0] * (2 - len(h))
        hx[1] = (hx[1] - 1) % p
        g = poly_gcd(f, trim(hx), p)
        if len(g) > 1:
            degs += [k] * ((len(g) - 1) // k)
            f = poly_div(f, g, p)
            h = poly_rem(h, f, p)
    if len(f) > 1:
        degs.append(len(f) - 1)
    return degs


def primes_from(lo, hi):
    return [p for p in range(lo, hi)
            if all(p % q for q in range(2, int(p ** 0.5) + 1))]


class DegreeTables:
    """For P_e (shift=+1) and Q_e (shift=-1): masks[p][r] is the set of
    subset sums (as a bit mask) of the factor degrees modulo p when
    d = r mod p; all bits are set when the prime gives no information."""

    def __init__(self, e):
        self.e = e
        self.K = factorial(e) * 2 ** e
        self.full = (1 << (e + 1)) - 1
        self.target = 1 | (1 << e)
        self.primes = primes_from(13, 2000)      # all larger than e
        require(e < 13, "the primes used must be larger than e")
        for n in (e, e - 1):                     # K P_e has coefficients in Z[d]
            for j in range(n // 2 + 1):
                require(self.K % (factorial(j) * factorial(n - 2 * j) * 2 ** j) == 0,
                        "K clears the denominators")
        self.tab = {}

    def entry(self, p, r):
        """(mask for P_e, mask for Q_e) for d = r mod p."""
        masks = []
        rc = [to_int(self.K * c) for c in R_coeffs(self.e, r)]
        for shift in (1, -1):
            f = rc[:]
            f[0] += shift * self.K
            f = [c % p for c in f]
            mask = self.full
            if f[-1]:
                degs = factor_degrees(f, p)
                if degs is not None:
                    require(sum(degs) == self.e, "factor degrees")
                    mask = 1
                    for k in degs:
                        mask |= mask << k
            masks.append(mask)
        self.tab[p][r] = tuple(masks)
        return self.tab[p][r]

    def prove(self, d):
        """Returns (P irreducible proved, Q irreducible proved, primes used)."""
        mp = mq = self.full
        target = self.target
        tab = self.tab
        for n, p in enumerate(self.primes):
            if p not in tab:
                tab[p] = [None] * p
            r = d % p
            t = tab[p][r]
            if t is None:
                t = self.entry(p, r)
            mp &= t[0]
            mq &= t[1]
            if mp == target and mq == target:
                return True, True, n + 1
        return mp == target, mq == target, len(self.primes)


# ---------------------------------------------------------------------------
# Steps 2-4
# ---------------------------------------------------------------------------
def divisors_with_integral_X1(e, C):
    """All d | C with (N(d,e)+1)/2 an integer, i.e. N(d,e) odd.
    The parity of N(d,e) depends only on d mod 2^K when 2^K > e (Lucas)."""
    f = factorize(C)
    v2 = f.pop(2, 0)
    K = e.bit_length()
    period = 1 << K
    odd = [(comb(r + period + e - 1, e) + comb(r + period + e - 2, e - 1)) % 2
           for r in range(period)]
    powers = [[q ** k for k in range(n + 1)] for q, n in sorted(f.items())]
    for combo in product(*powers):
        u = 1
        for x in combo:
            u *= x
        for a in range(v2 + 1):
            d = u << a
            if odd[d % period]:
                yield d
            elif a >= K:                 # d = 0 mod 2^K from here on
                break


def lemma_excludes(e, d, tables):
    """True if the lemma excludes dimension d (see step 4 in the header)."""
    half = comb(d + e - 1, e) + comb(d + e - 2, e - 1) + 1
    require(half % 2 == 0, "|X_1| is an integer")
    x1 = half // 2
    okp, okq, used = tables.prove(d)
    if okp and okq:
        return "both", used
    if okp and (x1 - 1) % e:
        return "P", used
    if okq and x1 % e:
        return "Q", used
    return None, used


def run(e, log):
    log("e = %d" % e)
    self_test(e)
    C = step1(e, log)
    fC = factorize(C)
    exp_C, exp_S = TABLE.get(e, (None, None))
    log("  C_e = %s   %s" % (fmt_factors(fC),
        "" if exp_C is None else
        ("(as tabulated)" if fC == exp_C else
         "(DIFFERENT from the tabulated value %s)" % fmt_factors(exp_C))))

    t0 = time.time()
    tables = DegreeTables(e)
    count = both = 0
    max_used = 0
    failures = []
    for d in divisors_with_integral_X1(e, C):
        if d < 3 * e + 1:
            continue
        count += 1
        okp, okq, used = tables.prove(d)
        max_used = max(max_used, used)
        if okp and okq:
            both += 1
        else:
            failures.append(d)
    log("  step 2: |S_e| = %d   %s" % (count,
        "" if exp_S is None else
        ("(as tabulated)" if count == exp_S else
         "(DIFFERENT from the tabulated value %d)" % exp_S)))
    log("  step 3: P_e and Q_e proved irreducible for %d of %d dimensions in S_e"
        " (at most %d primes needed, largest %d)   [%.0fs]"
        % (both, count, max_used, tables.primes[max_used - 1] if max_used else 0,
           time.time() - t0))
    for d in failures[:20]:
        log("          NOT PROVED for d = %d" % d)

    small_ok = True
    special = []
    n_small = 0
    for d in range(3, 3 * e + 1):
        if (comb(d + e - 1, e) + comb(d + e - 2, e - 1)) % 2 == 0:
            continue
        n_small += 1
        how, _ = lemma_excludes(e, d, tables)
        if how is None:
            small_ok = False
            log("          NOT EXCLUDED: d = %d" % d)
        elif how != "both":
            special.append("d=%d (only %s_e proved irreducible)" % (d, how))
    log("  step 4: 3 <= d <= %d: %d dimensions with |X_1| integral, %s%s"
        % (3 * e, n_small, "all excluded" if small_ok else "SOME NOT EXCLUDED",
           "; special cases: " + ", ".join(special) if special else ""))
    ok = (not failures) and small_ok
    return ok, (exp_C is None or fC == exp_C) and (exp_S is None or count == exp_S)


def main():
    es = [int(a) for a in sys.argv[1:]] or list(range(3, 13))

    def log(s):
        print(s, flush=True)

    all_ok = all_match = True
    for e in es:
        ok, match = run(e, log)
        all_ok &= ok
        all_match &= match
    log("RESULT: nonexistence %s for e in %s; tabulated values of C_e and |S_e| %s"
        % ("VERIFIED" if all_ok else "NOT VERIFIED", es,
           "reproduced" if all_match else "NOT reproduced"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
