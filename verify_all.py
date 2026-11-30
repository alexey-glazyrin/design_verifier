"""Verify every certificate of this package.

    python verify_all.py              all certificates, one process
    python verify_all.py -j 4         four processes
    python verify_all.py -j 4 e5_     only the files whose name contains "e5_"
    python verify_all.py --lp-only    only the linear programming certificates

For each line of certificates.csv the file is checked against its SHA-256, verified in exact arithmetic by
verify_certificate.py, and the parameters and the bound B are compared with the table.  The LP certificates
in certificates/lp are verified by verify_lp.py.  The exit code is 0 only if everything is valid.
(The computation for the sizes M + 1 has its own programs in almost_tight/.)

Maintainer option: --make-manifest rewrites certificates.csv from the files found in certificates/sdp."""
import sys, os, csv, glob, json, time, hashlib
from fractions import Fraction as Fr
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIELDS = ["e", "d", "s", "M", "N", "degree", "B", "N_minus_B", "psd_test", "file", "sha256"]


def dec9(x):
    """Exact rounding of a non-negative rational to 9 decimals."""
    q = round(Fr(x) * 10 ** 9)
    return f"{q // 10 ** 9}.{q % 10 ** 9:09d}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def work(rel):
    import verify_certificate as vc
    t0 = time.time(); path = os.path.join(HERE, rel.replace("/", os.sep))
    try:
        digest = sha256(path)
        res = vc.verify(vc.load_certificate(path), quiet=True)
        e, d, s = res["e"], res["d"], res["s"]
        M = comb(d + e - 1, e) + comb(d + e - 2, e - 1)
        row = dict(e=e, d=d, s=s, M=M, N=res["N"], degree=res["D"], B=dec9(res["B"]), N_minus_B=dec9(res["N"] - res["B"]) if res["ok"] else "",
                   psd_test=res["psd"], file=rel, sha256=digest)
        return dict(ok=res["ok"], row=row, seconds=time.time() - t0, error="")
    except Exception as err:                                     # a failed structural check, a damaged file, ...
        return dict(ok=False, row=dict(file=rel), seconds=time.time() - t0, error=f"{type(err).__name__}: {err}")


def main():
    args = sys.argv[1:]; jobs = 1; make = False; pats = []; lp_only = False
    while args:
        a = args.pop(0)
        if a == "-j":
            jobs = int(args.pop(0))
        elif a == "--make-manifest":
            make = True
        elif a == "--lp-only":
            lp_only = True
        else:
            pats.append(a)
    if lp_only:
        import verify_lp
        lps = sorted(glob.glob(os.path.join(HERE, "certificates", "lp", "*.json")))
        lp_bad = sum(not verify_lp.verify(json.load(open(fn))) for fn in lps)
        print(f"LP certificates: {len(lps) - lp_bad} of {len(lps)} valid")
        print("ALL VALID" if lps and not lp_bad else "SOME CERTIFICATES ARE INVALID")
        return 0 if lps and not lp_bad else 1
    manifest = os.path.join(HERE, "certificates.csv")
    if make:
        expect = {}
        rels = sorted("certificates/sdp/" + os.path.basename(p) for p in glob.glob(os.path.join(HERE, "certificates", "sdp", "*.json.xz")))
    else:
        with open(manifest, newline="", encoding="utf8") as fh:
            expect = {r["file"]: r for r in csv.DictReader(fh)}
        rels = list(expect)
    rels = [r for r in rels if all(p in r for p in pats)]
    t0 = time.time(); results = []; bad = 0
    if jobs > 1:
        import multiprocessing as mp
        pool = mp.Pool(jobs); it = pool.imap_unordered(work, rels)
    else:
        it = map(work, rels)
    for n, res in enumerate(it, 1):
        row = res["row"]; ok = res["ok"]; note = res["error"]
        if ok and not make:
            exp = expect[row["file"]]
            diff = [k for k in FIELDS if str(row[k]) != exp[k]]
            if diff:
                ok = False; note = "differs from certificates.csv in " + ", ".join(diff)
        bad += not ok; results.append(row)
        if ok:
            print(f"[{n}/{len(rels)}] VALID    e={row['e']} d={row['d']} s={row['s']} N={row['N']} D={row['degree']} B={row['B']} ({row['psd_test']}) "
                  f"{os.path.basename(row['file'])} [{res['seconds']:.0f}s]", flush=True)
        else:
            print(f"[{n}/{len(rels)}] INVALID  {row['file']}  {note} [{res['seconds']:.0f}s]", flush=True)
    if make and not bad and not pats:
        results.sort(key=lambda r: (r["e"], r["d"], r["s"]))
        with open(manifest, "w", newline="", encoding="utf8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(results)
        print(f"wrote {manifest} ({len(results)} rows)")
    print(f"SDP certificates: {len(rels) - bad} of {len(rels)} valid [{time.time() - t0:.0f}s]")
    lp_bad = 0; lps = sorted(glob.glob(os.path.join(HERE, "certificates", "lp", "*.json"))) if not pats else []
    if lps:
        import verify_lp
        for fn in lps:
            lp_bad += not verify_lp.verify(json.load(open(fn)))
        print(f"LP certificates: {len(lps) - lp_bad} of {len(lps)} valid")
    print("ALL VALID" if not (bad or lp_bad) else "SOME CERTIFICATES ARE INVALID")
    return 1 if (bad or lp_bad) else 0


if __name__ == "__main__":
    sys.exit(main())
