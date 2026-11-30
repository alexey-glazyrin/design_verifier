"""Independent check of the data in table1/ (Table 1 of the paper: C_e, |S_e| and the irreducibility of
P_e and Q_e for every d in S_e, 3 <= e <= 12).

Nothing in table1/ is executed.  Its JSON and npz files are read as data and compared with what
check_almost_tight.py (in this folder) computes by itself, in exact integer arithmetic.  Requires numpy.

    python verify_table1_data.py                 all parts, about 3 minutes
    python verify_table1_data.py H 12            selected parts:  sha H low 8 9 10 11 12

sha   the SHA-256 sums listed in table1/irreducibility/SHA256SUMS.json;
H     table1/resultants/e*_H_coefficients.json: all coefficients of H_e(d,m) = Res_x(P_e, g) / d^2 equal the
      ones obtained here by evaluation and interpolation; L_e and C_e are recomputed from them;
low   e = 3..7: the recorded dimensions are exactly S_e, each record is one factor of degree e, and
      irreducibility is proved again here; the stored finite-field certificates for e = 6, 7 are replayed;
8 9 10   every stored factor-degree pattern modulo p is recomputed, the list of dimensions equals S_e, and
      every certificate (a list of primes for P_e and for Q_e) is replayed;
11 12 every listed dimension belongs to S_e and their number is |S_e|, every stored pattern is recomputed,
      and the proof is replayed for all dimensions with the patterns computed here.

How a list of primes proves irreducibility: for a prime p > e that does not divide the leading coefficient of
the integer polynomial e! 2^e P_e (at the given d), the degree of every rational factor is a sum of degrees of
irreducible factors modulo p, counted with multiplicity.  If no k with 1 <= k <= e/2 is such a sum for all
the primes of the list, the polynomial is irreducible over Q.  The patterns depend only on d modulo p.

The script ends with RESULT: ALL CHECKS PASSED, or stops at the first failed check."""
import gzip
import hashlib
import json
import os
import sys
import time
from fractions import Fraction as Fr
from math import comb, factorial, gcd, lcm

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_almost_tight as ca  # noqa: E402

ALL_PARTS = ["sha", "H", "low", "8", "9", "10", "11", "12"]
PARTS = sys.argv[1:] or ALL_PARTS
T0 = time.time()


def path(*parts):
    """A file below table1/ (with the long-path prefix that Windows needs for deep folders)."""
    p = os.path.join(HERE, "table1", *parts)
    return "\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\") else p


def load_json(*parts):
    with open(path(*parts), encoding="utf-8") as fh:
        return json.load(fh)


def say(*a):
    print("[%4.0fs]" % (time.time() - T0), *a, flush=True)


def need(cond, msg):
    if not cond:
        raise SystemExit("CHECK FAILED: " + msg)


def C_of(e):
    C = 1
    for p, k in ca.TABLE[e][0].items():
        C *= p ** k
    return C


def is_prime(n):
    return n > 1 and all(n % q for q in range(2, int(n ** 0.5) + 1))


def good_residues(e):
    """Residues of d modulo 2^k (2^k > e) for which |X_1| is an integer, from exact binomial
    coefficients at three lifts of every residue."""
    period = 1 << e.bit_length()
    good = set()
    for r in range(period):
        vals = {(comb(n + e - 1, e) + comb(n + e - 2, e - 1) + 1) % 2 == 0
                for n in (r + period, r + 2 * period, r + 5 * period)}
        need(len(vals) == 1, "the parity of 2|X_1| is periodic")
        if vals.pop():
            good.add(r)
    return period, good


def my_S(e):
    S = sorted(d for d in ca.divisors_with_integral_X1(e, C_of(e)) if d >= 3 * e + 1)
    need(len(S) == ca.TABLE[e][1], "|S_%d|" % e)
    return S


def degree_multiset(f, p):
    """Sorted degrees, with multiplicities, of the irreducible factors over F_p of the polynomial with
    coefficients f (low to high, reduced modulo p, leading coefficient nonzero, degree < p)."""
    n = len(f) - 1
    f = ca.monic(f, p)
    degs = []
    while len(f) > 1:                                    # f = (squarefree part) * gcd(f, f')
        der = ca.trim([(i * c) % p for i, c in enumerate(f)][1:])
        need(der, "the derivative is nonzero (p > e)")
        g = ca.poly_gcd(f, der, p)
        sq = ca.poly_div(f, g, p) if len(g) > 1 else f
        dd = ca.factor_degrees(sq, p)
        need(dd is not None, "squarefree part")
        degs += dd
        f = g
    need(sum(degs) == n, "the degrees add up to the degree")
    return sorted(degs)


class Masks:
    """Factor degrees modulo p, with multiplicities, and the possible degrees 1..e/2 of a rational factor
    (bit k of a mask stands for degree k)."""

    def __init__(self, e):
        self.e = e
        self.K = factorial(e) * 2 ** e
        self.full = sum(1 << k for k in range(1, e // 2 + 1))
        self.cache = {}

    def degrees(self, p, r, sign):
        """None if the degree drops modulo p, else the sorted degrees of the irreducible factors."""
        key = (p, r, sign)
        if key not in self.cache:
            e = self.e
            f = [ca.to_int(self.K * c) for c in ca.R_coeffs(e, r)]
            f[0] += sign * self.K
            f = [c % p for c in f]
            self.cache[key] = None if f[-1] == 0 else degree_multiset(f, p)
        return self.cache[key]

    def mask(self, p, r, sign):
        degs = self.degrees(p, r, sign)
        if degs is None:
            return self.full
        m = 1
        for k in degs:
            m |= m << k
        return m & self.full

    def table(self, p, sign):
        return np.array([self.mask(p, r, sign) for r in range(p)], dtype=np.uint8)


# ---------------------------------------------------------------------------
def part_sha():
    sums = load_json("irreducibility", "SHA256SUMS.json")
    for name, digest in sums.items():
        h = hashlib.sha256()
        with open(path("irreducibility", *name.split("/")), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        need(h.hexdigest() == digest, "SHA-256 of " + name)
    say("sha: the %d SHA-256 sums of table1/irreducibility agree" % len(sums))


def part_H():
    for e in range(3, 13):
        data = load_json("resultants", "e%d_H_coefficients.json" % e)
        need(data["variables"] == ["d", "m"], "variables")
        theirs = {}
        for a, b, num, den in data["coefficients"]:
            need((a, b) not in theirs, "duplicate term")
            theirs[(a, b)] = Fr(int(num), int(den))
        coef, _ = ca.resultant_coefficients(e)
        need(all(c == 0 for i in (0, 1) for c in coef[i]), "d^2 divides the resultant")
        mine = {(i - 2, k): c for i in range(2, len(coef)) for k, c in enumerate(coef[i]) if c}
        need(mine == theirs, "H_%d differs from the resultant computed here" % e)
        L = 1
        for c in theirs.values():
            L = lcm(L, c.denominator)
        c_e = theirs[(0, 0)]
        need(c_e == Fr(2 ** (e * e - 2), e ** (e + 2)), "c_e")
        need(all(a != 0 or b == 0 for a, b in theirs), "H_e(0,m) is constant")
        C = L * c_e
        need(C.denominator == 1, "C_e is an integer")
        fC = ca.factorize(int(C))
        need(fC == ca.TABLE[e][0], "C_%d" % e)
        ver = load_json("resultants", "e%d_verification.json" % e)
        need({int(p): k for p, k in ver["C_factorization"].items()} == fC and int(ver["L"]) == L
             and ver["candidate_count"] == ca.TABLE[e][1] and ver["H_terms"] == len(theirs),
             "e%d_verification.json" % e)
        say("H: e = %2d: all %4d coefficients of H_e agree; C_e = %s, |S_e| = %d"
            % (e, len(theirs), ca.fmt_factors(fC), ca.TABLE[e][1]))


def part_low():
    recs = load_json("irreducibility", "check_structure_low_e_flint_irreducibility.json")["records"]
    for e in range(3, 8):
        S = my_S(e)
        seen = {"P": set(), "Q": set()}
        mine = [r for r in recs if int(r["e"]) == e]
        for r in mine:
            need(r["native_integer_factorization_degrees"] == [[e, 1]], "record e=%d d=%s" % (e, r["d"]))
            seen[r["polynomial"]].add(int(r["d"]))
        need(seen["P"] == set(S) and seen["Q"] == set(S) and len(mine) == 2 * len(S), "dimensions for e=%d" % e)
        tables = ca.DegreeTables(e)
        need(all(tables.prove(d)[:2] == (True, True) for d in S), "irreducibility for e=%d" % e)
        say("low: e = %d: the %d records cover exactly S_e (%d dimensions), each is one factor of degree %d; "
            "irreducibility proved again here" % (e, len(mine), len(S), e))
    for e, name in ((6, "check_structure_e6_irreducibility.json"), (7, "check_sdp_e7_irreducibility.json")):
        S = set(my_S(e))
        K = factorial(e) * 2 ** e
        full = sum(1 << k for k in range(1, e // 2 + 1))
        seen = {"P": set(), "Q": set()}
        maxp = 0
        recs = load_json("irreducibility", name)
        for r in recs:
            d, sign = int(r["d"]), {"P": 1, "Q": -1}[r["polynomial"]]
            need(r["status"] == "irreducible" and d not in seen[r["polynomial"]], "record e=%d d=%d" % (e, d))
            f = [ca.to_int(K * c) for c in ca.R_coeffs(e, d)]
            f[0] += sign * K
            content = 0
            for c in f:
                content = gcd(content, c)
            prim = [c // content for c in f]
            if prim[-1] < 0:
                prim = [-c for c in prim]
            need([int(v) for v in r["primitive_coeffs"]] == prim[::-1], "coefficients e=%d d=%d" % (e, d))
            mask = full
            for st in r["steps"]:
                p = st["p"]
                need(is_prime(p) and p > e and prim[-1] % p != 0, "prime of a certificate")
                degs = degree_multiset([c % p for c in prim], p)
                need(degs == sorted(st["degrees"]), "factor degrees e=%d d=%d p=%d" % (e, d, p))
                m = 1
                for k in degs:
                    m |= m << k
                mask &= m
                need([k for k in range(1, e // 2 + 1) if mask >> k & 1] == st["possible_factor_degrees_after"],
                     "possible degrees e=%d d=%d p=%d" % (e, d, p))
                maxp = max(maxp, p)
            need(mask == 0, "the certificate for e=%d d=%d does not prove irreducibility" % (e, d))
            seen[r["polynomial"]].add(d)
        need(seen["P"] == S and seen["Q"] == S, "dimensions of the finite-field certificates for e=%d" % e)
        say("low: e = %d: the %d finite-field certificates in %s cover exactly S_e; coefficients and factor "
            "degrees recomputed, every certificate proves irreducibility (largest prime %d)"
            % (e, len(recs), name, maxp))


def part_8910(e):
    M = Masks(e)
    C = C_of(e)
    name = "check_sdp_cached_irreducibility_e%d" % e
    summary = load_json("irreducibility", name + "_summary.json")
    need({int(p): k for p, k in summary["C_factorization"].items()} == ca.TABLE[e][0], "C_e in the summary")
    cache = load_json("irreducibility", name + "_modular_cache.json")
    for a in cache:
        p, r, sign = a["p"], a["d_residue"], a["sign"]
        need(is_prime(p) and p > e and 0 <= r < p and sign in (1, -1), "cache key")
        degs = M.degrees(p, r, sign)
        if a["factor_degrees"] is None:
            need(degs is None and a["mask"] == M.full, "degree drop at p=%d r=%d" % (p, r))
        else:
            need(degs == sorted(a["factor_degrees"]) and a["mask"] == M.mask(p, r, sign),
                 "factor degrees at p=%d r=%d" % (p, r))
    S = my_S(e)
    ds = []
    maxp = 0
    with gzip.open(path("irreducibility", name + "_certificates.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            d = int(entry["d"])
            need(C % d == 0, "d divides C_e")
            ds.append(d)
            for label, sign in (("P", 1), ("Q", -1)):
                allowed = M.full
                for p in entry[label]:
                    need(is_prime(p) and p > e, "certificate prime")
                    allowed &= M.mask(p, d % p, sign)
                    maxp = max(maxp, p)
                need(allowed == 0, "the certificate for d=%d (%s) does not prove irreducibility" % (d, label))
    need(ds == S, "the dimensions are not S_%d" % e)
    say("%d: %d stored patterns recomputed; the %d dimensions are exactly S_e; every certificate proves that "
        "P_e and Q_e are irreducible (largest prime %d)" % (e, len(cache), len(ds), maxp))


def replay(e, M, primes, ids, decode, cutoff, stored=None, chunk=1000000):
    """Membership in S_e and the irreducibility proof for all candidates, in chunks.
    decode(ids) -> (exponent of 2, exponents of the odd primes)."""
    bases = sorted(q for q in ca.TABLE[e][0] if q != 2)
    period, good = good_residues(e)
    tabs = {p: (M.table(p, 1), M.table(p, -1)) for p in primes}
    smallest = None
    last = 0
    n = len(ids)
    for lo in range(0, n, chunk):
        part = ids[lo:lo + chunk].astype(np.int64)
        a, exps = decode(part)
        need(int(a.max()) <= ca.TABLE[e][0][2] and all(int(ex.max()) <= ca.TABLE[e][0][q]
                                                       for q, ex in zip(bases, exps)), "d divides C_e")
        res = np.array([pow(2, j, period) for j in range(int(a.max()) + 1)], dtype=np.int64)[a]
        for q, ex in zip(bases, exps):
            res = res * np.array([pow(q, j, period) for j in range(int(ex.max()) + 1)], dtype=np.int64)[ex] % period
        need(bool(np.all(np.isin(res, sorted(good)))), "|X_1| is an integer")
        small = np.ones(len(part), dtype=bool)          # candidates that could be below the cutoff
        for q, ex in zip(bases, exps):
            k = 0
            while q ** (k + 1) < cutoff:
                k += 1
            small &= ex <= k
        for i in np.nonzero(small)[0]:
            d = 1 << int(a[i])
            for q, ex in zip(bases, exps):
                d *= q ** int(ex[i])
            need(d >= cutoff, "d >= 3e + 1")
            smallest = d if smallest is None else min(smallest, d)
        curP = np.full(len(part), M.full, dtype=np.uint8)
        curQ = curP.copy()
        firstP = np.zeros(len(part), dtype=np.int64)
        firstQ = firstP.copy()
        for p in primes:
            r = np.array([pow(2, j, p) for j in range(int(a.max()) + 1)], dtype=np.int64)[a]
            for q, ex in zip(bases, exps):
                r = r * np.array([pow(q, j, p) for j in range(int(ex.max()) + 1)], dtype=np.int64)[ex] % p
            curP &= tabs[p][0][r]
            curQ &= tabs[p][1][r]
            firstP[(firstP == 0) & (curP == 0)] = p
            firstQ[(firstQ == 0) & (curQ == 0)] = p
        need(not curP.any() and not curQ.any(), "irreducibility is not proved for some dimension")
        if stored is not None:
            need(np.array_equal(firstP, stored[0][lo:lo + chunk].astype(np.int64))
                 and np.array_equal(firstQ, stored[1][lo:lo + chunk].astype(np.int64)), "stored certifying primes")
        last = max(last, int(firstP.max()), int(firstQ.max()))
    return smallest, last


def part_11():
    e = 11
    M = Masks(e)
    data = np.load(path("irreducibility", "e11_irreducibility_audit", "certificate.npz"), allow_pickle=False)
    ids = data["candidate_ids"]
    need(len(ids) == ca.TABLE[e][1], "the number of candidates is |S_11|")
    need(bool(np.all(ids[1:] > ids[:-1])) and int(ids[-1]) < 112 * 58 * 29 * 20, "distinct candidates")
    primes = [int(v) for v in data["primes"]]
    need(all(is_prime(p) and p > e for p in primes), "primes")
    compared = 0
    for p in primes:
        st, tp, tq = data["computed_%d" % p], data["P_%d" % p], data["Q_%d" % p]
        for r in range(p):
            if st[r] == 0:
                continue
            for sign, t in ((1, tp), (-1, tq)):         # stored bit k-1 stands for degree k
                need(M.mask(p, r, sign) >> 1 == int(t[r]), "stored mask at p=%d r=%d" % (p, r))
                need(st[r] == 1 or M.degrees(p, r, sign) is None, "degree drop at p=%d r=%d" % (p, r))
                compared += 1

    def decode(x):                                       # d = 2 * 3^b * 5^c * 7^f * 11^g
        return (np.ones(len(x), dtype=np.int64),
                (x // (58 * 29 * 20), (x // (29 * 20)) % 58, (x // 20) % 29, x % 20))

    smallest, last = replay(e, M, primes, ids, decode, 3 * e + 1)
    say("11: %d distinct dimensions, all in S_11 (smallest %d), so the list is S_11; %d stored patterns "
        "recomputed; P_e and Q_e proved irreducible for every dimension with the %d primes up to %d "
        "(the last one needed is %d)" % (len(ids), smallest, compared, len(primes), max(primes), last))


def part_12():
    e = 12
    M = Masks(e)
    summary = load_json("irreducibility", "irreducibility_e12", "summary.json")
    arch = np.load(path("irreducibility", "irreducibility_e12", "modular_certificates.npz"), allow_pickle=False)
    ids = arch["candidate_ids"]
    nodd = 141 * 62 * 31 * 35
    need(len(ids) == ca.TABLE[e][1], "the number of candidates is |S_12|")
    need(bool(np.all(ids[1:] > ids[:-1])) and int(ids[-1]) < 3 * nodd, "distinct candidates")
    primes = [int(p) for p in summary["primes"]]
    need(all(is_prime(p) and p > e for p in primes), "primes")
    recs = load_json("irreducibility", "irreducibility_e12", "modular_factorizations.json")
    for rec in recs:
        p, r, sign = rec["p"], rec["residue"], rec["sign"]
        degs = M.degrees(p, r, sign)
        if rec["degree_drop"]:
            need(degs is None and rec["mask"] == M.full, "degree drop at p=%d r=%d" % (p, r))
        else:
            theirs = sorted(len(f["coefficients"]) - 1 for f in rec["factors"] for _ in range(f["multiplicity"]))
            need(degs == theirs and rec["mask"] == M.mask(p, r, sign), "factor degrees at p=%d r=%d" % (p, r))

    def decode(x):                                       # d = 2^a * 3^b * 5^c * 7^f * 11^g
        rest = x % nodd
        return x // nodd, (rest // (62 * 31 * 35), (rest // (31 * 35)) % 62, (rest // 35) % 31, rest % 35)

    smallest, last = replay(e, M, primes, ids, decode, 3 * e + 1,
                            stored=(arch["P_final_prime"], arch["Q_final_prime"]))
    say("12: %d distinct dimensions, all in S_12 (smallest %d), so the list is S_12; %d stored patterns "
        "recomputed; P_e and Q_e proved irreducible for every dimension with the %d primes up to %d; the "
        "prime that completes each proof equals the stored one" % (len(ids), smallest, len(recs), len(primes), last))


for part in PARTS:
    need(part in ALL_PARTS, "unknown part " + part)
    if part == "sha":
        part_sha()
    elif part == "H":
        part_H()
    elif part == "low":
        part_low()
    elif part in ("8", "9", "10"):
        part_8910(int(part))
    elif part == "11":
        part_11()
    else:
        part_12()
say("RESULT: ALL CHECKS PASSED (%s)" % " ".join(PARTS))
