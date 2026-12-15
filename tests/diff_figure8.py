#!/usr/bin/env python3
"""
diff_figure8.py -- compare two figure-8 correlator files.

    python3 diff_figure8.py REF.h5 TEST.h5 [--th T --dmin D] [--tol 1e-10] [--verbose]

Two file formats are understood, told apart by their dataset names:

  MT    A2AFourQuarkContractionMT (Test_figure8_compare), <name>.<traj>.h5:
        groups <name>_<g1>_<g2>_sort<n> with a complex 'correlator' over the
        operator window th + [dmin, dmax] -- an attribute when short (Grid's
        HDF5 writer), a dataset otherwise. The <name>_ prefix (the file name
        up to the first '.') is stripped, so any two closers with the same
        gammas and sctypes match.

  fig8  A2AFigureEight (Test_figure8_gpu), <name>_<ioname>_t<tsep>.<traj>.h5:
        <g1>_<g2>_sort<n>_dt_<tK>, a length-nt correlator over
        tau = t_op - t_K, for every t_K.

MT vs MT and fig8 vs fig8 compare every common key. MT vs fig8 (in either
order) takes the fig8 dt_<th> entries, slices them to
tau = dmin .. dmin + len - 1 and matches them against the MT window
vectors; --th and --dmin are the values the compare test was run with.

Prints the relative L2 difference of every dataset over tol (all with
--verbose), the worst one, and PASS/FAIL; the exit code is non-zero on FAIL.

Examples:
    # Masaaki route A vs route B (compare test run with --all-routes)
    python3 diff_figure8.py fq_out/fq_B.0.h5 fq_out/fq_A.0.h5
    # CPU MT vs GPU A2AFigureEight
    python3 diff_figure8.py cpu/fq_out/fq_B.0.h5 \\
        gpu/fq_out/fig8_Gamma5_0_0_0_t3.0.h5 --th 14 --dmin 0
    # GPU regression, every output file of two runs
    for f in old/fq_out/fig8_*.h5; do
        python3 diff_figure8.py $f new/fq_out/$(basename $f) --tol 1e-12; done
"""

import argparse
import os
import re
import sys

import h5py
import numpy as np

FIG8_KEY = re.compile(r"_dt_\d+(/|$)")


def to_complex(raw):
    if raw.dtype.names and "re" in raw.dtype.names:
        return raw["re"].astype(np.float64) + 1j * raw["im"].astype(np.float64)
    if np.iscomplexobj(raw):
        return raw.astype(np.complex128)
    if raw.ndim >= 1 and raw.shape[-1] == 2:
        return raw[..., 0].astype(np.float64) + 1j * raw[..., 1].astype(np.float64)
    return raw.astype(np.complex128)


FIG8_STEM_TAIL = re.compile(r"_[A-Za-z0-9]+(_-?\d+){3}_t\d+$")


def load(path):
    """All datasets and attributes, keyed with the module prefix stripped.

    The prefix is the file stem for MT files (<name>.<traj>.h5); fig8 files
    (<name>_<ioname>_t<tsep>.<traj>.h5) prefix only <name>.
    """
    stem = os.path.basename(path).split(".")[0]
    raw = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            raw[name] = to_complex(obj[()])
        for attr, val in obj.attrs.items():
            raw[name + "/" + attr] = to_complex(np.asarray(val))

    with h5py.File(path, "r") as f:
        f.visititems(visit)

    for module in (stem, FIG8_STEM_TAIL.sub("", stem)):
        if raw and all(k.startswith(module + "_") for k in raw):
            return {k[len(module) + 1:]: v for k, v in raw.items()}
    return raw


def is_fig8(data):
    return any(FIG8_KEY.search(k) for k in data)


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
        d2 = np.sum(np.abs(b - a) ** 2)
        # A zero reference (e.g. a t_K outside --translations) passes only
        # if the test is zero too.
        rel = np.sqrt(d2 / n2) if n2 > 0 else (0.0 if d2 == 0 else np.inf)
        if rel > worst or worst_key is None:
            worst_key, worst = k, rel
        if verbose or rel > tol:
            print(f"  {k:<48} rel {rel:.3e}")
        ok = ok and rel <= tol
    print(f"  {len(keys)} datasets, worst {worst_key} rel {worst:.3e}  "
          f"{'PASS' if ok else 'FAIL'} (tol {tol:.0e})")
    return ok


def fig8_window(fig8, mt, th, dmin):
    """Map A2AFigureEight entries at t_K = th onto the MT file's keys."""
    out = {}
    tag = f"_dt_{th}"
    for k, v in fig8.items():
        stem, sep, attr = k.partition("/")
        if not stem.endswith(tag):
            continue
        key = stem[:-len(tag)] + sep + attr
        n = len(mt[key]) if key in mt else len(v) - dmin
        out[key] = v[dmin:dmin + n]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", help="reference file")
    ap.add_argument("test", help="file to check")
    ap.add_argument("--th", type=int, default=None, help="t_K of the MT file (MT vs fig8)")
    ap.add_argument("--dmin", type=int, default=None, help="dmin of the MT file (MT vs fig8)")
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    for p in (args.ref, args.test):
        if not os.path.exists(p):
            print(f"ERROR: missing file {p}")
            return 1
    ref, test = load(args.ref), load(args.test)
    for p, d in ((args.ref, ref), (args.test, test)):
        if not d:
            print(f"ERROR: no datasets in {p}")
            return 1

    ref_name, test_name = args.ref, args.test
    if is_fig8(ref) != is_fig8(test):
        if args.th is None or args.dmin is None:
            ap.error("MT vs fig8 needs --th and --dmin (the compare test's values)")
        win = f" dt_{args.th} tau {args.dmin}.."
        if is_fig8(ref):
            ref, ref_name = fig8_window(ref, test, args.th, args.dmin), ref_name + win
        else:
            test, test_name = fig8_window(test, ref, args.th, args.dmin), test_name + win

    return 0 if compare(ref_name, ref, test_name, test, args.tol, args.verbose) else 1


if __name__ == "__main__":
    sys.exit(main())
