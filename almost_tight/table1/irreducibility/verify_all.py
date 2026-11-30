"""Verify all saved certificates (and directly refactor e=3,...,7)."""
from pathlib import Path
import subprocess
import sys
base = Path(__file__).resolve().parent
scripts = [
    "check_structure_low_e_flint_irreducibility.py",
    "check_sdp_8910_verify_certificates.py",
    "verify_e11_irreducibility_certificate.py",
    "check_irreducibility_e12_certificates.py",
]
for script in scripts:
    print("VERIFYING:", script, flush=True)
    subprocess.run([sys.executable, str(base / script)], cwd=base, check=True)
print("ALL UPDATED TABLE 1 IRREDUCIBILITY CHECKS PASSED", flush=True)
