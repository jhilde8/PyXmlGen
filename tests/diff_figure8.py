#!/usr/bin/env python3
"""
diff_figure8.py -- compare the four-quark correlator files written by
Test_figure8_compare (A2AFourQuarkContractionMT, and later A2AFigureEight).

Each closer module <name> writes <dir>/<name>.<traj>.h5 with one group per
(gamma pair, structure) named <name>_<g1>_<g2>_sort<n>, holding a complex
'correlator' vector over the operator window -- an attribute of the group
when short (Grid's HDF5 writer), a dataset otherwise. Both are read and
matched across
modules by stripping the module-name prefix, so any two closers with the
same gammas and sctypes can be compared.

Usage:
    python3 diff_figure8.py [--dir fq_out] [--traj 0] [--ref fq_B]
                            [--test fq_A fq_AB] [--tol 1e-10] [--verbose]

Per pair it prints the relative L2 difference of every dataset, the worst
one, and PASS/FAIL against tol; the exit code is non-zero if any pair fails.
"""

import argparse
import os
import sys

import h5py
import numpy as np


def to_complex(raw):
    if raw.dtype.names and "re" in raw.dtype.names:
        return raw["re"].astype(np.float64) + 1j * raw["im"].astype(np.float64)
    if np.iscomplexobj(raw):
        return raw.astype(np.complex128)
    if raw.ndim >= 1 and raw.shape[-1] == 2:
        return raw[..., 0].astype(np.float64) + 1j * raw[..., 1].astype(np.float64)
    return raw.astype(np.complex128)


def load(path, module):
    out = {}

    def strip(name):
        return name[len(module) + 1:] if name.startswith(module + "_") else name

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out[strip(name)] = to_complex(obj[()])
        for attr, val in obj.attrs.items():
            out[strip(name) + "/" + attr] = to_complex(np.asarray(val))

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return out


def compare(ref_name, ref, test_name, test, tol, verbose):
    print(f"\n{test_name} vs {ref_name}")
    keys = sorted(set(ref) | set(test))
    worst_key, worst = None, 0.0
    ok = True
    for k in keys:
        if k not in ref or k not in test:
            side = ref_name if k not in ref else test_name
            print(f"  {k:<48} MISSING in {side}")
            ok = False
            continue
        a, b = ref[k], test[k]
        if a.shape != b.shape:
            print(f"  {k:<48} SHAPE {a.shape} vs {b.shape}")
            ok = False
            continue
        n2 = np.sum(np.abs(a) ** 2)
        rel = np.sqrt(np.sum(np.abs(b - a) ** 2) / n2) if n2 > 0 else np.inf
        if rel > worst or worst_key is None:
            worst_key, worst = k, rel
        if verbose or rel > tol:
            print(f"  {k:<48} rel {rel:.3e}")
        ok = ok and rel <= tol
    print(f"  {len(keys)} datasets, worst {worst_key} rel {worst:.3e}  "
          f"{'PASS' if ok else 'FAIL'} (tol {tol:.0e})")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="fq_out")
    ap.add_argument("--traj", type=int, default=0)
    ap.add_argument("--ref", default="fq_B")
    ap.add_argument("--test", nargs="+", default=["fq_A", "fq_AB"])
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    def path(m):
        return os.path.join(args.dir, f"{m}.{args.traj}.h5")

    ref = load(path(args.ref), args.ref)
    if not ref:
        print(f"ERROR: no datasets in {path(args.ref)}")
        return 1
    all_ok = True
    for m in args.test:
        if not os.path.exists(path(m)):
            print(f"\n{m}: MISSING file {path(m)}")
            all_ok = False
            continue
        all_ok = compare(args.ref, ref, m, load(path(m), m), args.tol, args.verbose) and all_ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
