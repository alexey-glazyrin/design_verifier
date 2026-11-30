UPDATED TABLE 1: EXACT PYTHON VERIFICATION
2026-11-27

RESULT
Every supplied C_e and |S_e| agrees for e=3,...,12.

HOW TO REPRODUCE
1. Install Python 3 and python-flint 0.9.0:
   python -m pip install python-flint==0.9.0
2. Run the complete resultant check:
   python verify_updated_table1.py
   A subset can be selected, e.g. python verify_updated_table1.py 6 12
3. Independently enumerate candidate dimensions (standard library only):
   python verify_candidate_counts.py

METHOD
R_e = C_e^(d/2)(x) + C_(e-1)^(d/2)(x).
P_e = R_e+1.
n(d) = [binomial(d+e-1,e)+binomial(d+e-2,e-1)+1]/2.
h is constructed from the quotient P_e(x)/(x-alpha) and exact spherical moments.
g = n*h - m*R'_e.
The FULL bivariate H_e(d,m)=Resultant_x(P_e,g)/d^2 is computed with exact rational coefficients.
L_e is the least common multiple of every coefficient denominator; m is never
specialized to zero before computing L_e.
H_e(0,m)=2^(e^2-2)/e^(e+2) is checked. C_e=L_e*H_e(0,m).
For every row, all coefficients multiplied by L_e are integers, and the
highest-d coefficient at m=0 is +1/L_e or -1/L_e. This proves minimality.

CANDIDATE COUNTS
S_e={d>=3e+1: d divides C_e and n(d) is an integer}.
The integrality condition is equivalent to (e & (d-2))==0.
Counts were obtained both from divisor residue distributions and from direct
enumeration of odd divisors with all potentially admissible powers of 2.
Both methods agree on all ten rows.

FILES
eN_verification.json: exact constants, factorizations, degrees and checks.
eN_H_coefficients.json: ALL exact coefficients of H_N.
  Record format: [d exponent, m exponent, numerator string, denominator string].

SCOPE
This verifies the updated Table 1. It does not certify irreducibility of
P_e and Q_e for every newly enlarged candidate set.
