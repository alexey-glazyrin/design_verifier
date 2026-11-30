# Certificates of nonexistence of spherical designs

This repository contains machine-checkable certificates showing that spherical 2e-designs with
N = M(d,e) + s points do not exist in S^{d-1} for 265 triples (e, d, s), together with a short program that
verifies them in exact rational arithmetic. Here M(d,e) = C(d+e-1, e) + C(d+e-2, e-1) is the
Delsarte–Goethals–Seidel lower bound for the size of a 2e-design.

The certificates come from a three-point semidefinite program (Definitions 6.6 and 6.8 of the accompanying
paper, "Almost tight spherical 2e-designs"; Table 3 there lists them). The repository also contains

- the three polynomials of the classical two-point linear programming bound that the paper uses for the
  smallest sizes (Appendix B, Table 4), with an exact verifier;
- the exact computations behind the nonexistence of designs with M(d,e) + 1 points for 3 ≤ e ≤ 12
  (Theorem 4.5 and Table 1), with programs that check them.

## Verify everything

Requirements: Python 3.8 or newer and `numpy`. Nothing else.

```
python verify_all.py -j 4
python almost_tight/check_almost_tight.py
python almost_tight/verify_table1_data.py
```

The first command checks every semidefinite certificate against its SHA-256 in `certificates.csv`, verifies
it, compares the result with the table, and then verifies the linear programming certificates. It ends with
`ALL VALID` and exit code 0. The full run took 14 minutes with a single process on a laptop; a single
certificate takes between one second and about half a minute, and each process needs about 0.5 GB of memory.
The output of that run is in `verification_log.txt`. The other two commands concern the sizes M + 1 and are described
in the section "Almost tight designs" below; they take about 5 and 3 minutes.

To verify single files, or only the linear programming certificates:

```
python verify_certificate.py certificates/sdp/cert_e2_d5_s2_D8.json.xz
python verify_lp.py certificates/lp/lp_e3_d4.json
python verify_all.py --lp-only
```

## Results

Each certificate excludes one size. The table below collects them into lower bounds: in every row, all sizes
M+1, ..., M+s are excluded, so a spherical 2e-design in S^{d-1} is either tight (M points) or has at least
the number of points in the last column (this is Table 2 of the paper). The size M+1 is excluded by the
theorems on almost tight designs (Theorems 4.1 and 4.5 of the paper). In the rows (e, d) = (3, 4), (3, 5)
and (3, 10) the next sizes, up to 32, 53 and 282 points, are excluded by the linear programming bounds of
`certificates/lp`. Every other size is excluded by a semidefinite certificate.

| e | d | M(d,e) | lower bound for designs that are not tight |
|---|---|---|---|
| 2 | 3 | 9 | 12 |
| 2 | 4 | 14 | 17 |
| 2 | 5 | 20 | 23 |
| 3 | 3 | 16 | 19 |
| 3 | 4 | 30 | 34 |
| 3 | 5 | 50 | 55 |
| 3 | 10 | 275 | 285 |
| 3 | 11 | 352 | 363 |
| 3 | 12 | 442 | 454 |
| 3 | 13 | 546 | 558 |
| 3 | 14 | 665 | 677 |
| 3 | 15 | 800 | 811 |
| 3 | 16 | 952 | 960 |
| 4 | 3 | 25 | 28 |
| 4 | 18 | 7125 | 7149 |
| 4 | 19 | 8645 | 8669 |
| 4 | 20 | 10395 | 10418 |
| 4 | 21 | 12397 | 12421 |
| 4 | 22 | 14674 | 14696 |
| 4 | 23 | 17250 | 17271 |
| 4 | 24 | 20150 | 20170 |
| 4 | 25 | 23400 | 23418 |
| 4 | 26 | 27027 | 27040 |
| 5 | 27 | 197316 | 197319 |
| 5 | 28 | 232841 | 232872 |
| 5 | 29 | 273296 | 273299 |

The full list of the 265 excluded triples, with the exact bound B of each certificate, is in
`certificates.csv` (it is Table 3 of the paper).

## Contents

| Path | What it is |
|---|---|
| `verify_certificate.py` | the verifier for the semidefinite certificates (one file, about 500 lines) |
| `verify_lp.py` | the verifier for the linear programming certificates (pure Python, no numpy) |
| `verify_all.py` | runs both over the whole repository |
| `verification_log.txt` | output of `verify_all.py` |
| `certificates.csv` | one line per semidefinite certificate: e, d, s, M, N, kernel degree D (column `degree`), bound B, N - B, test used for positive semidefiniteness, file, SHA-256 |
| `certificates/sdp/` | 265 certificates, `cert_e{e}_d{d}_s{s}_D{D}.json.xz` (205 MB in total, at most 5.2 MB each) |
| `certificates/lp/` | the 3 polynomials of the linear programming bounds (Table 4 of the paper) |
| `almost_tight/` | the computations for the sizes M + 1 with 3 ≤ e ≤ 12: Theorem 4.5 and Table 1 (see below) |
| `LICENSE` | the license of this repository (CC BY 4.0) |

## What a certificate proves

Notation: P_l is the Gegenbauer polynomial of S^{d-1} with P_l(1) = 1; R_e is the sum of h_k P_k over k ≤ e,
where h_k is the dimension of the space of harmonics of degree k; P = -R_e / s;
g(u,v,t) = 1 + 2uvt - u² - v² - t²; and h(u,v,t) = g(P(u), P(v), P(t)).

For a 2e-design with N = M + s points, every inner product u of two distinct points satisfies |P(u)| ≤ 1,
and the inner products (u, v, t) of every triple of distinct points satisfy g ≥ 0 and h ≥ 0, with h = 0 when
s = 2 (see the paper for these facts and for the three-point bound used below).

A certificate contains

- a polynomial f = Σ f_l P_l with f_0 = 0 and f_l ≥ 0 for l > 2e;
- symmetric matrices G_k, k = 0, ..., D, one for each block Y_k of the three-point (Bachoc–Vallentin)
  kernels of degree D, positive semidefinite on the rows that the design conditions leave active (row i of
  block k is active when k + i = 0 or k + i > 2e). They define F(u,v,t) = Σ ⟨G_k, S_k(u,v,t)⟩, where S_k is
  Y_k averaged over the six permutations of (u, v, t);
- sums of squares proving the two polynomial identities

  ```
  -1 - f(u) - 3 F(u,u,1) = q0(u) + (1 - P(u)^2) q1(u)
  -F(u,v,t) = Q0 + (1 - P(u)^2) Qu + (1 - P(v)^2) Qv + (1 - P(t)^2) Qt + g Qg + h Qh
  ```

  where Qh is any polynomial when s = 2 and a sum of squares when s ≥ 3.

The identities give f(u) + 3F(u,u,1) ≤ -1 for all admissible inner products and F(u,v,t) ≤ 0 for all
admissible triples. The three-point bound then gives N ≤ B, where
B = 1 + F(1,1,1) + Σ_{l≥1} f_l (Theorem 6.7 of the paper). A certificate has B < N, which is a contradiction.

The verifier rebuilds every polynomial from the definitions and checks, with `fractions.Fraction` throughout:

1. the sign conditions on f and the structure of the matrices G_k;
2. both identities, coefficient by coefficient;
3. positive semidefiniteness of every Gram matrix. All but two are stored as L Lᵀ with an integer matrix L.
   The Gram matrices of q0 and Q0 are stored as L Lᵀ/den² + ε·diag(v_i²) + Δ with a rational matrix Δ; either
   ε·diag(v_i²) + Δ is diagonally dominant after scaling by diag(v) (`gershgorin` in `certificates.csv`), or the
   whole matrix is written as R Rᵀ + E with a dyadic matrix R and E is checked to be diagonally dominant
   (`cholesky`);
4. B < N.

Floating point is used in one place only: in the `cholesky` test it proposes the matrix R. The remainder E is
then computed and checked exactly, so the conclusion does not depend on rounding. On a different machine the
proposed R may differ in its last digits; the test has a wide margin for this.

## Certificate files

A semidefinite certificate is a JSON object, compressed with xz. Integers are JSON integers of arbitrary
size, rational numbers are strings such as `"93/1000"` or `"0.03"`, and arrays are stored as
`{"shape": [rows, columns], "data": [...]}` in row-major order.

| Key | Meaning |
|---|---|
| `e`, `d`, `s`, `N` | the case: no 2e-design with N = M(d,e) + s points in S^{d-1} |
| `D`, `Dsos` | kernel degree, and half the degree of the two identities |
| `denominator` | common denominator `den` of the integer data |
| `c`, `r` | the identities are written in the variable x with u = c + r·x (same for v, t) |
| `f_numerator` | f_l · den for l = 0, 1, ... (the first entry is 0) |
| `free_G{k}_numerator` | G_k · den outside the active rows |
| `factor_G{k}_active` | L with (active block of G_k) = L Lᵀ / den² |
| `factor_pair_q0`, `factor_pair_pm` | factors L of the Gram matrices of q0 and q1 |
| `factor_triple_q0`, `factor_triple_{u,v,t}_pm`, `factor_gram_q` | factors for Q0, Qu, Qv, Qt, Qg |
| `factor_gram_h`, `hnorm` | s ≥ 3: factor for Qh, which multiplies h / hnorm |
| `h_multiplier_numerator` | s = 2: coefficients · den of Qh |
| `eps`, `eps_triple`, `padw_pair`, `padw_triple` | ε and the weights v for q0 and Q0 |
| `delta_pair`, `delta_triple` | the matrices Δ for q0 and Q0 |

Monomials are ordered by total degree and then as produced by `monomials()` in `verify_certificate.py`.

## Linear programming certificates

`certificates/lp/lp_e3_d4.json`, `lp_e3_d5.json` and `lp_e3_d10.json` are the three polynomials of Table 4 of
the paper. Each file contains e, d, M(d,e), the integer coefficients `a` of a polynomial f = Σ a_l P_l, and
the lower bound it proves. `verify_lp.py` checks that a_0 > 0, that a_l ≤ 0 for l > 2e, that f > 0 on [-1, 1]
(by a Sturm sequence), and that the recorded bound is the smallest integer that is at least f(1)/a_0. Every
2e-design in S^{d-1} then has at least that many points; the header of `verify_lp.py` gives the argument. The
bounds are 33, 54 and 283 points for 6-designs in S^3, S^4 and S^9.

## Almost tight designs (sizes M + 1)

The nonexistence of designs with M(d,e) + 1 points for 3 ≤ e ≤ 12 and all d > 2 (Theorem 4.5 of the paper)
does not use certificates of the kind above. It rests on a finite computation, which is given here twice,
by two programs written independently of each other.

**1. One self-contained program.** `almost_tight/check_almost_tight.py` carries out the whole computation
with exact integer arithmetic (Python standard library only):

```
python almost_tight/check_almost_tight.py          # e = 3, ..., 12, about 5 minutes
python almost_tight/check_almost_tight.py 3 4 5    # selected e
```

For every e it computes the resultant Res_x(P_e, g) as a polynomial in d and m, the integer
C_e, the set S_e of dimensions d ≥ 3e + 1 that divide C_e and make |X_1| an integer, and
proves that P_e and Q_e are irreducible over Q for every d in S_e. Irreducibility is proved
from the degrees of the factors modulo several primes. The dimensions 3 ≤ d ≤ 3e are treated
in the same way; there P_e or Q_e is reducible only for (e, d) = (3, 6), (9, 4) and (12, 4), as stated in
the paper. The output of a complete run is in `almost_tight/check_log.txt`.

**2. Stored data for Table 1.** `almost_tight/table1/` contains the computation that produced Table 1 of
the paper:

| Path | What it is |
|---|---|
| `table1/table1.nb` | Mathematica notebook that computes H_e, L_e, C_e and \|S_e\|, with its output for e = 3, ..., 12 |
| `table1/resultants/` | all coefficients of H_e(d, m) = Res_x(P_e, g) / d² for e = 3, ..., 12 (`e*_H_coefficients.json`), the constants L_e, C_e and \|S_e\| derived from them (`e*_verification.json`), and two checking programs: `verify_updated_table1.py` recomputes the resultants, `verify_candidate_counts.py` recounts the sets S_e |
| `table1/irreducibility/` | for every d in S_e, the data proving that P_e and Q_e are irreducible: the record of the complete factorizations for e ≤ 7 (with finite-field certificates for e = 6, 7), and for e ≥ 8 the factor degrees modulo primes together with the primes used for each dimension; also the programs that check these files (`verify_all.py` runs them) and `SHA256SUMS.json` |

Both subfolders have a `README.txt` that describes their files and methods. The checking programs stored
there need `sympy` and, most of them, `python-flint` in addition to `numpy`, and one of them
(`verify_e11_irreducibility_certificate.py`) uses a module that exists only on Linux and macOS.

`almost_tight/verify_table1_data.py` checks this stored data without running any of those programs and
without these extra packages (it needs only `numpy`):

```
python almost_tight/verify_table1_data.py          # about 3 minutes
```

It compares every coefficient of every H_e with the resultant computed by `check_almost_tight.py`,
recomputes L_e and C_e, checks that the stored lists of dimensions are exactly the sets S_e, recomputes
every stored factor-degree pattern, and replays the irreducibility proof for all 11,595,398 dimensions.
Its output is in `almost_tight/table1_data_log.txt`. The stored data covers the dimensions d ≥ 3e + 1;
the dimensions 3 ≤ d ≤ 3e are covered by `check_almost_tight.py`.

Both computations give the values of Table 1:

| e | C_e | size of S_e |
|---:|:---|---:|
| 3 | 2^17 3^3 | 2 |
| 4 | 2^37 3^10 | 18 |
| 5 | 2^65 3^12 5^7 | 156 |
| 6 | 2^92 3^23 5^16 | 308 |
| 7 | 2^122 3^35 5^18 7^11 | 4101 |
| 8 | 2^185 3^39 5^20 7^22 | 48308 |
| 9 | 2^247 3^73 5^22 7^24 | 85130 |
| 10 | 2^298 3^103 5^41 7^26 | 88447 |
| 11 | 2^348 3^111 5^57 7^28 11^19 | 1883836 |
| 12 | 2^430 3^140 5^61 7^30 11^34 | 9485092 |

## Notes

- Each certificate was produced by a numerical solver and then rounded to rational numbers. The solver is not
  trusted: only the exact checks above matter.
- Which test proved positive semidefiniteness is recorded in the column `psd_test` of `certificates.csv`.
- Triples that the two-point linear program already excludes are not listed among the semidefinite
  certificates.

## License

The contents of this repository are licensed under the Creative Commons Attribution 4.0 International
License (CC BY 4.0); see `LICENSE` or https://creativecommons.org/licenses/by/4.0/. To give attribution,
cite the paper: A. Glazyrin and H. Nozaki, "Almost tight spherical 2e-designs".
