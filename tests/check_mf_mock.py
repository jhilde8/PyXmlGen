"""Mock replica trees for mf_scan / check_mf.report, one per failure mode.

    python3 tests/check_mf_mock.py <scratch dir>

Writes two small replica trees of two fields in Hadrons' timeSliceIO layout
(<field>.<traj>/<ioname>.tNNNN.h5, dataset <ioname>/a2aMatrix, chunked
(1, c, c) with Fletcher32 only), the second field with another chunk size,
then breaks the trees one way each and checks what mf_scan.scan reports:

    a only          b missing one file        -> missing in b
    unwritten chunk a file with a block never written -> bad in a
    truncated copy  a file cut short          -> bad (unreadable) in a
    one value       b differs in one element  -> MISMATCH, one chunk
    chunk shape     b written with other chunks -> MISMATCH on the layout
    stray name      a .tmp beside the files   -> extra, field still complete

Every other file must come out good, and an untouched field complete.
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "production"))

from mf_scan import FieldSpec, scan
from check_mf import report

TRAJ = 1000
NT = 4
IONAMES = ("g5_p000", "g5_p001")


def write(path, ioname, shape, chunk, seed, skip_block=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(seed).standard_normal(shape) * (1 + 1j)
    with h5py.File(path, "w") as f:
        d = f.create_group(ioname).create_dataset(
            "a2aMatrix", shape=shape, dtype="c16", chunks=chunk,
            fletcher32=True)
        c = chunk[1]
        for i in range(0, shape[1], c):
            for j in range(0, shape[2], c):
                if skip_block and (i, j) == (c, c):
                    continue
                d[:, i:i + c, j:j + c] = data[:, i:i + c, j:j + c]


def build(root, specs, chunks):
    for rep in ("a", "b"):
        for spec in specs:
            for k, io in enumerate(IONAMES):
                for t in range(NT):
                    write(root / f"mf.{rep}" / f"{spec.name}.{TRAJ}"
                          / f"{io}.t{t:04d}.h5", io, spec.shape,
                          chunks[spec.name], seed=1000 * k + t)


def main():
    root = Path(sys.argv[1]) / "check_mf_mock"
    shutil.rmtree(root, ignore_errors=True)
    specs = [FieldSpec("mf_x", len(IONAMES), NT, (1, 70, 90)),
             FieldSpec("emf_y", len(IONAMES), NT, (1, 50, 40))]
    chunks = {"mf_x": (1, 32, 32), "emf_y": (1, 16, 16)}
    build(root, specs, chunks)
    a = root / "mf.a"
    b = root / "mf.b"
    x = f"mf_x.{TRAJ}"

    (b / x / "g5_p000.t0002.h5").unlink()
    write(a / x / "g5_p000.t0001.h5", "g5_p000", (1, 70, 90), (1, 32, 32),
          seed=1, skip_block=True)
    full = (a / x / "g5_p001.t0000.h5").read_bytes()
    (a / x / "g5_p001.t0000.h5").write_bytes(full[: len(full) // 2])
    with h5py.File(b / x / "g5_p001.t0003.h5", "r+") as f:
        f["g5_p001/a2aMatrix"][0, 40, 50] += 1e-15
    write(b / x / "g5_p000.t0003.h5", "g5_p000", (1, 70, 90), (1, 16, 16),
          seed=3)
    (a / f"emf_y.{TRAJ}" / "g5_p000.t0000.h5.tmp").write_bytes(b"x")

    scans = scan(specs, [str(a), str(b)], TRAJ, workers=4)
    lines, complete = report("mock", TRAJ, scans, ["a", "b"])
    print("\n".join(lines))

    fx, fy = scans
    expect = [
        (fx.n_missing, [0, 1]),
        (sorted(fx.bad[0]), ["g5_p000.t0001.h5", "g5_p001.t0000.h5"]),
        (fx.bad[1], {}),
        (sorted(fx.mismatch), ["g5_p000.t0003.h5", "g5_p001.t0003.h5"]),
        (fx.good, 2 * NT - 5),
        (fy.complete(), True),
        (fy.extra[0], ("g5_p000.t0000.h5.tmp",)),
        (complete, False),
    ]
    failed = [(got, want) for got, want in expect if got != want]
    for got, want in failed:
        print(f"FAIL: got {got}, expected {want}")
    print("PASS" if not failed else f"{len(failed)} FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
