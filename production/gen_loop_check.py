"""Read stored loop propagators back and log their checksums and norm.

    gen_loop_check.py                         loop_c_h8 and loop_c_ama
    gen_loop_check.py loop_c_h16 loop_c_ama   any loops under LOOP_ROOT
    gen_loop_check.py --loop-root <dir> ...   loops somewhere else

The check that a configuration's charm vectors can be deleted. The meson-field
job builds the charm loop, writes it and keeps it in memory for the charm-loop
EMF, so nothing in that job ever reads the file back. This job does: one
MIO::LoadProp per loop, nothing else (no gauge field, no vectors). LoadProp
logs the NERSC and SciDAC A/B checksums of what it read and the field's
norm2. Compare them with the writing job's log:

    checksums   equal to the ones WriteProp logged (save_loop_c_*); they do
                not depend on the node layout, so they must match exactly
    norm2       equal to the "Loop propagator norm2" A2ALoopNew logged when
                it built the loop, to ~1e-12 relative: a reduction over ranks,
                so the last digits move with the node count

Both pass -> the file on disk is the loop that was computed, and the vectors
that built it are no longer needed.

A loop is a PropagatorField, 77.3 GB at 64^3 x 128 in double. Nothing consumes
the loaded fields, so size the job for every loop it lists being resident at
once, plus LoadProp's read buffer.
"""
import argparse
import sys
from pathlib import Path

# The toolkit (config, modules, hadrons_xml) lives one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import modules as M
from hadrons_xml import Job


def build_job(loops, loop_root=config.LOOP_ROOT, run_id="loop.check"):
    job = Job(run_id, schedule_file=config.schedule_file(run_id),
              graph_file=config.GRAPH)
    for name in loops:
        job.add(M.load_prop(name, f"{loop_root}/{name}",
                            format=config.PROP_IO_FORMAT))
    return job, run_id


def main():
    parser = argparse.ArgumentParser(
        description="Generate the loop read-back check job.")
    parser.add_argument("loops", nargs="*",
                        default=[f"loop_c_h{config.N_HIT}", "loop_c_ama"],
                        help="loop names under the loop root (default: the "
                             "charm loops of the production hit count and "
                             "the AMA hit)")
    parser.add_argument("--loop-root", default=config.LOOP_ROOT)
    args = parser.parse_args()

    job, run_id = build_job(args.loops, args.loop_root)
    out_dir = Path(config.OUTPUT_ROOT) / "production"
    job.write(out_dir / f"par.{run_id}.xml", out_dir / f"schedule.{run_id}.txt")
    print(f"wrote {run_id} ({' '.join(args.loops)}) to {out_dir}")


if __name__ == "__main__":
    main()
