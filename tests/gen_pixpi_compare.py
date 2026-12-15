#!/usr/bin/env python3
"""A2AMesonFieldProductJH par file for the products Test_pion_product_gpu
builds with MContraction::A2APixPi, on the same pion meson fields.

    gen_pixpi_compare.py MF_STEM [--traj N] [--deltas D ...] [--out DIR]

MF_STEM is A2AMesonField's output par, so the fields are
MF_STEM.<traj>/<ioname>.tNNNN.h5 (mf_pi in the test). Every Gamma5 field
there is taken; nt is the number of timeslice files and nLow, nHit follow
from one slice's shape, dense W x expanded V:

    ni = nLow + nHit*12,   nj = nLow + nHit*nt*12

Products as gen_pixpi: for every field pi_p, dR and dL at every Delta with
pi_-p on the right, named p001_dR2 etc. The par file is DIR/par.product.xml
and the products go to DIR/pixpi_out.<traj>/, the layout A2APixPi writes,
so diffs/diff_a2am.py compares the two trees by name.
"""
import argparse
import re
import sys
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Contractor"))

from contractor_xml import PixPiJob, axis
from gen_contract_2pt import ioname, mom_tag, negate
from gen_pixpi import product_tag

NSC = 12
GAMMA = "Gamma5"
TS_RE = re.compile(rf"^({GAMMA}_-?\d+_-?\d+_-?\d+)\.t(\d{{4}})\.h5$")


def scan(mf_dir):
    """{ioname: [t, ...]} of the timeslice files in mf_dir."""
    found = {}
    for path in mf_dir.iterdir():
        m = TS_RE.match(path.name)
        if m:
            found.setdefault(m.group(1), []).append(int(m.group(2)))
    if not found:
        sys.exit(f"no {GAMMA}_px_py_pz.tNNNN.h5 files in {mf_dir}")
    return found


def dims(mf_dir, name, nt):
    with h5py.File(mf_dir / f"{name}.t0000.h5", "r") as f:
        _, ni, nj = f[name]["a2aMatrix"].shape
    if (nj - ni) % (NSC * (nt - 1)):
        sys.exit(f"{name}: {ni} x {nj} is not dense W x expanded V at nt = {nt}")
    n_hit = (nj - ni) // (NSC * (nt - 1))
    return ni - n_hit * NSC, n_hit


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mf_stem", help="A2AMesonField output, e.g. mf_pi")
    parser.add_argument("--traj", type=int, default=0)
    parser.add_argument("--deltas", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--out", default="cpu")
    args = parser.parse_args()

    stem = Path(args.mf_stem).resolve()
    out = Path(args.out).resolve()
    mf_dir = Path(f"{stem}.{args.traj}")
    found = scan(mf_dir)
    nt = len(next(iter(found.values())))
    for name, ts in found.items():
        if sorted(ts) != list(range(nt)):
            sys.exit(f"{name}: timeslices {sorted(ts)} are not 0..{nt - 1}")
    n_low, n_hit = dims(mf_dir, next(iter(found)), nt)

    moms = {name: [int(p) for p in name.split("_")[1:]] for name in found}
    job = PixPiJob(nt, args.traj, args.traj + 1)
    for name in found:
        job.add_matrix(name, f"{stem}.@traj@/{name}.h5", name,
                       axis(True, n_low), axis(False, n_low))
    for name, mom in moms.items():
        partner = ioname(GAMMA, negate(mom))
        if partner not in found:
            sys.exit(f"{name} has no -p partner {partner} in {mf_dir}")
        for delta in args.deltas:
            for order, dl, dr in (("R", 0, delta), ("L", delta, 0)):
                tag = product_tag(mom, order, delta)
                job.add_product(name, partner, dl, dr,
                                f"{out}/pixpi_out.@traj@/{tag}.h5", tag)
    xml = job.write(out / "par.product.xml")
    print(f"{xml}: {len(found)} fields, nt = {nt}, nLow = {n_low}, nHit = {n_hit}, "
          f"{len(job.products)} products")


if __name__ == "__main__":
    main()
