"""Checks run_mock_cast.sh's outputs: the single-precision cast contractors
against the plain ones.

    python3 check_mock_cast.py <run dir>

For both contractors (corr_test_* FlexibleContractorDense, k2pipi_test_*
K2pipiContractorDense), every correlator dataset of every file:

    cast_f == dense_f   rounding single-precision inputs changes nothing
    cast_d == dense_f   rounding on read equals storing in single precision
    dense_d != dense_f  the cast happened; prints the largest relative difference

"==" is bit for bit for K2pipiContractorDense, which is deterministic, and a
relative 1e-13 for FlexibleContractorDense, whose threaded sums differ by
~1e-15 between two runs of the same par file; either is far below the ~1e-7
of the rounding. Exits nonzero if any requirement fails.
"""
import sys
from pathlib import Path

import h5py
import numpy as np


def correlators(directory):
    """{(file, dataset): complex array} of every */correlator."""
    out = {}
    for fn in sorted(Path(directory).glob("*.h5")):
        with h5py.File(fn, "r") as f:
            def take(name, obj):
                if name.endswith("/correlator"):
                    a = obj[()]
                    out[(fn.name, name)] = a["re"] + 1j * a["im"]
            f.visititems(take)
    return out


def main():
    run = Path(sys.argv[1])
    ok = True
    for stem, tol in (("corr_test", 1e-13), ("k2pipi_test", 0.)):
        c = {v: correlators(run / f"{stem}_{v}") for v in ("dense_d", "dense_f", "cast_f", "cast_d")}
        keys = set(c["dense_f"])
        if not keys or any(set(x) != keys for x in c.values()):
            print(f"{stem}: FAIL, the four runs do not hold the same correlators")
            ok = False
            continue
        for a, b in (("cast_f", "dense_f"), ("cast_d", "dense_f")):
            bad = [k for k in keys
                   if np.max(np.abs(c[a][k] - c[b][k])) > tol * np.max(np.abs(c[b][k]))]
            ok &= not bad
            how = "bit for bit" if tol == 0 else f"to {tol:.0e} relative"
            print(f"{stem}: {a} == {b} {how} on {len(keys) - len(bad)}/{len(keys)} "
                  f"correlators{'' if not bad else ', FAIL: ' + ', '.join(map(str, bad[:3]))}")
        rel = max(np.max(np.abs(c["dense_d"][k] - c["dense_f"][k]))
                  / max(np.max(np.abs(c["dense_d"][k])), 1e-300) for k in keys)
        same = sum(np.array_equal(c["dense_d"][k], c["dense_f"][k]) for k in keys)
        ok &= rel > 0
        print(f"{stem}: dense_d vs dense_f largest relative difference {rel:.2e}, "
              f"{same}/{len(keys)} identical{'' if rel > 0 else ', FAIL: no cast'}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
