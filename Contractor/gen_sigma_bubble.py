"""The sigma vacuum bubble, by BubbleContractorDense: the self-trace of the
at-rest ll Identity field,

    B_sigma[t] = tr[ll(t)],   t = 0 .. nt-1,

the disconnected piece of the sigma two-point function and the bubble of the
K -> sigma type 4 (the T4 of gen_k2pipi times B_sigma).

    gen_sigma_bubble.py                         h8, every smearing state
    gen_sigma_bubble.py h16 --width w2p03_n11   one state, its own par file
    gen_sigma_bubble.py ama                     the AMA hit, sloppy and exact

The tag picks the fields as in gen_k2pipi (ama the AMA preset, any hN the
production one). The sigma is smeared as the pions, so each smearing state
(unsmeared plus config.SMEAR_LADDER) is its own bubble. By default one par
file holds every state, one bubble each (the ll field is ~61 GB at 8 hits,
~122 GB at 16, so all three states fit a quarter node even at 16); --width
selects states, each in its own par file.

Names. Each bubble is <matrix>_bubble, the matrix named as gen_contract_2pt
names it (ll[_<acc>][_<width>]_p000), so

    ll_w2p03_n11_p000_bubble
    ll_exact_p000_bubble

one file per bubble, <output>/<name>.<traj>.h5, under
<CONTRACTION_ROOT>/contract_sigma_bubble_<tag> (the tag always, h8 too:
bubble names carry no hit count).

Par files go to <OUTPUT_ROOT>/contractor/sigma_bubble/
par.sigma_bubble.<tag>[.<width>].xml, with TRAJ_START / TRAJ_END left for the
submission script to substitute, as for gen_k2pipi.

The par format is the <bubble> one of contractor_xml.BubbleJob, the
BubbleContractorDense verified against BubbleContractorDWC by the mock suite.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from contractor_xml import BubbleJob
from gen_contract_2pt import PRESETS, field_file, ioname, mom_tag, smearings

REST = [0, 0, 0]


def build(preset, smears, output):
    """One par file: the sigma bubble for every accuracy of the preset and
    every smearing state in `smears`."""
    job = BubbleJob(config.N_T, output, "TRAJ_START", "TRAJ_END")
    row, col = config.field_axes("ll")
    for acc in preset["accuracies"]:
        for smear in smears:
            name = f"ll{acc}{smear}_{mom_tag(REST)}"
            job.add_matrix(name=name,
                           file=field_file("ll", config.IDENTITY, REST, preset, acc, smear),
                           dataset=ioname(config.IDENTITY, REST), row=row, col=col)
            job.add_bubble(f"{name}_bubble", [(name, 0)])
    return job


def main():
    widths = [s[1:] or "unsmeared" for s in smearings()]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tag", nargs="?", default=PRESETS["production"]["tag"],
                        help="hit tag of the fields: hN for N sloppy hits, or "
                             "ama for the AMA hit, sloppy and exact")
    parser.add_argument("--width", nargs="+", choices=widths,
                        help="smearing states, each in its own par file "
                             "(default: every state, together)")
    args = parser.parse_args()

    ama = args.tag == PRESETS["ama"]["tag"]
    preset = dict(PRESETS["ama" if ama else "production"], tag=args.tag)
    output = f"{config.CONTRACTION_ROOT}/contract_sigma_bubble_{args.tag}"
    out_dir = Path(config.OUTPUT_ROOT) / "contractor" / "sigma_bubble"

    def smear_of(width):
        return "" if width == "unsmeared" else f"_{width}"
    if args.width:
        tasks = [([smear_of(w)], f"par.sigma_bubble.{args.tag}.{w}.xml") for w in args.width]
    else:
        tasks = [(smearings(), f"par.sigma_bubble.{args.tag}.xml")]
    for smears, filename in tasks:
        job = build(preset, smears, output)
        path = job.write(out_dir / filename)
        print(f"wrote {path}: {', '.join(job.bubbles)}")
    print(f"  correlators   {output}/")


if __name__ == "__main__":
    main()
