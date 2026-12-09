"""Single-particle two-point functions from the dense-W meson fields.

    gen_contract_2pt.py                  8-hit production set
    gen_contract_2pt.py --tag ama        the AMA correction hit, both accuracies
    gen_contract_2pt.py --no-average     one correlator per source timeslice
    gen_contract_2pt.py --channel kaon   just the kaon
    gen_contract_2pt.py --channel kaon sigma [--tag ama]
                                         the at-rest kaon and sigma, one par
                                         file (par.2pt_kaon_sigma_p000.xml)
    gen_contract_2pt.py --pairs all --no-average --tag h8 \\
        --traj-start 1400 --traj-end 1700 --traj-step 20
                                         every pion momentum pair, per source
    gen_contract_2pt.py --channel pion --no-average --tag h16 \\
        --width w2p03_n11 w4p1_n45 --traj-start 1380
                                         back-to-back pions, one par file per
                                         momentum and width

One par file per momentum, holding every two-point function at that momentum
for every smearing state: unsmeared plus each rung of config.SMEAR_LADDER.
--width selects states instead, and then each selected state gets its own par
file per momentum, so a task holds only that state's fields (at 16 hits a
non-zero pion momentum is two ~120 GB fields per state). It also restricts
--pairs all to the selected states, one par file each as before.

All pairs (--pairs all). The pion only, for every unordered pair of the 27
momenta: 378 contractions per smearing state, one par file per state, the
same smearing at source and sink. The other 351 ordered pairs follow from
cyclicity of the trace (see pion_pairs) and are rebuilt in the analysis.
These are the inputs of the pipi D diagram. Its two traces exchange gluons,
so pairs whose momenta do not match are physical and feed the off-diagonal
momentum shells of the GEVP. Every par file holds all 27 fields of its
state, ~1.7 TB at 8 hits: one whole Riker node (2.2 TB) per file, so the
three states are three nodes. Each back-to-back pair of the default mode is
there in one order or the other, so a --pairs all run also gives the
single-pion two-point functions.

--tag picks the whole input. ama is the AMA preset: the 1-hit fields under
MF_AMA_BASE, sloppy and exact in each par file. Any hN is the production
preset with that tag (mf_pi_<tag>...). A given tag, h8 included, also goes on
the correlator directory, contract_2pt_<tag>, and the par files (_<tag>),
because correlator names carry no hit count and an h8 configuration can also
have h16 fields. Without --tag the fields are h8 and nothing is tagged.

    kaon   tr[sl(t) ls(0)]               at rest only, so only in p000
    sigma  tr[ll(t) ll(0)]               at rest only, so only in p000
    pion   tr[pi^p(t) pi^-p(0)]          27 momenta, back to back

The fields also exist in the 001 shell, but a moving kaon or sigma belongs
with a moving-frame pipi analysis, so both stay at rest for now.

FlexibleContractorDense loads every field a contraction uses before the first
one runs, so a par file's footprint is the sum of its fields: at 8 hits a
non-zero pion momentum is six 61 GB fields, about 370 GB, inside a quarter
node's 544 GB. The AMA set is 1-hit and a quarter of that even with both
accuracies.

Each non-zero pion field is loaded by two par files, its own momentum's and its
partner's (p001 and p00m1 both need both fields). Grouping by shell or by +-p
pair would remove that; deliberately left for later.

Momentum-shell averaging, and averaging p against -p, is post-processing.

The kaon and sigma par file (--channel kaon sigma) holds, per smearing state,
ll (61 GB), ls (53 GB) and sl (3 GB) at 8 hits: ~350 GB over the three
states, inside a quarter node; the AMA set is ~130 GB for both accuracies.

The sigma here is only the connected piece tr[ll(t) ll(0)]; its disconnected
piece is the vacuum bubble, from BubbleContractorDense.

Names. Each contraction is named source_0_sink, from matrix names built to
read as the correlator: field, accuracy, smearing, then momentum,

    pi_w2p03_n11_p001_0_pi_w2p03_n11_p00m1
    sl_exact_w4p1_n45_p000_0_ls_exact_w4p1_n45_p000

with the full smearing rung tag, the same string the meson field directories
carry; --no-average appends _noavg. Momentum tags are filename-safe (m for
minus); ioname() renders the raw integers A2AMesonField used for the HDF5
group. Every name is distinct, so all par files of a preset share one
correlator directory, <name>.<traj>.h5 each.

Par files all land in output/contractor/ as par.<tag>.xml, tag being
2pt_<momentum> (2pt_<momentum>_<width> with --width) plus trailing modifiers
(_ama, _noavg, _single), so tag, par file and log line up.

Storage precision study (--cast-single). The same par files, for
FlexibleContractorDenseCast, which rounds every field to single precision on
read and contracts in double: what storing the fields in single precision
would give. The correlators go to <out>_single, beside the double ones they
are compared against, and the par files carry _single.

Axes come from config.field_axes: the left leg is the row, dense for a W --
W_s for sl, W_l for ls and pi -- and the right leg the expanded V col.
"""
import argparse
import sys
from pathlib import Path

# The toolkit (config, contractor_xml) lives one level up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from contractor_xml import FlexibleJob

TRAJ = 1520

# The AMA job solves one hit twice (config.AMA_HIT), so its fields are 1-hit;
# the contractor reads the hit count off each field's dimensions.
PRESETS = {
    "production": dict(tag="h8", accuracies=[""], base=config.MF_BASE,
                       n_hit=config.N_HIT, out="contract_2pt"),
    "ama": dict(tag="ama", accuracies=["_sloppy", "_exact"],
                base=config.MF_AMA_BASE, n_hit=1, out="contract_2pt_ama"),
}


def smearings():
    """Unsmeared, then every ladder rung by its full tag -- the suffix
    gen_meson_fields puts on the smeared field stems."""
    return [""] + [f"_{rung_tag}" for rung_tag, _, _ in config.SMEAR_LADDER]


def ioname(gamma, mom):
    """A2AMesonField::ionameFn -- the HDF5 group and the file basename. mom_ is
    vector<vector<Real>>, so integers render bare: Gamma5_1_-1_0."""
    return gamma + "_" + "_".join(str(int(p)) for p in mom)


def field_file(field, gamma, mom, preset, acc, smear):
    """A2AMesonField::filenameFn, with @traj@ left for the contractor.
    timeSliceIO appends .t%04d before the .h5, which the contractor does
    itself, so this is the whole-field path."""
    stem = f"mf_{field}_{preset['tag']}{acc}{smear}"
    return f"{preset['base']}/{stem}.@traj@/{ioname(gamma, mom)}.h5"


def mom_tag(mom):
    """Filename-safe momentum: p000, p001, p00m1, p1m10."""
    return "p" + "".join(("m" if p < 0 else "") + str(abs(int(p))) for p in mom)


def negate(mom):
    return [-p for p in mom]


CHANNELS = ("pion", "kaon", "sigma")


def momenta(channels):
    """(momentum tag, products) per par file, where a product is the list of
    legs (field, gamma, mom) in trace order. The kaon and sigma are at rest
    only."""
    for mom in config.PION_MOM:
        products = []
        if "pion" in channels:
            products.append([("pi", config.GAMMA5, mom),
                             ("pi", config.GAMMA5, negate(mom))])
        if "kaon" in channels and not any(mom):
            products.append([("sl", config.GAMMA5, mom),
                             ("ls", config.GAMMA5, mom)])
        if "sigma" in channels and not any(mom):
            products.append([("ll", config.IDENTITY, mom),
                             ("ll", config.IDENTITY, mom)])
        if products:
            yield mom_tag(mom), products


def pion_pairs():
    """Every unordered pair of pion momenta, source first, the source no later
    than the sink in config.PION_MOM. The trace is cyclic and every source
    and sink time is computed, so the reversed pair is a relabelling,
        C_{q->p}(dt, s) = C_{p->q}((dt + s) % nt, (nt - s) % nt),
    rebuilt in the analysis."""
    moms = config.PION_MOM
    return [[("pi", config.GAMMA5, moms[i]), ("pi", config.GAMMA5, moms[j])]
            for i in range(len(moms)) for j in range(i, len(moms))]


def build(products, preset, translation_average, smears, trajs):
    """One par file: every two-point function of `products`, for every
    accuracy and every smearing state in `smears`. A matrix used more than
    once -- the pion at p000 in the default mode, every pion field with
    --pairs all -- is declared once.

    translations is always 0..nt-1 and the sink sweeps every separation. With
    the average off each source is its own dataset <name>_dt_<dt>, written
    raw; the averaged one divides by the number of translations."""
    traj_start, traj_end, traj_step = trajs
    job = FlexibleJob(nt=config.N_T,
                      output=f"{config.CONTRACTION_ROOT}/{preset['out']}",
                      traj_start=traj_start, traj_end=traj_end, traj_step=traj_step)
    for acc in preset["accuracies"]:
        for smear in smears:
            for legs in products:
                names = []
                for field, gamma, mom in legs:
                    name = f"{field}{acc}{smear}_{mom_tag(mom)}"
                    if name not in job.matrices:
                        row, col = config.field_axes(field)
                        job.add_matrix(name=name,
                                       file=field_file(field, gamma, mom, preset, acc, smear),
                                       dataset=ioname(gamma, mom), row=row, col=col)
                    names.append(name)
                source, sink = names
                job.add_contraction(
                    name=f"{source}_0_{sink}" + ("" if translation_average else "_noavg"),
                    terms=[(source, "source", 0), (sink, "sink", 0)],
                    translations=f"0..{config.N_T - 1}", min_t=0, max_t=config.N_T - 1,
                    translation_average=translation_average)
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--channel", nargs="+", choices=CHANNELS + ("all",),
                        default=["all"],
                        help="one or more of pion, kaon, sigma; all is every "
                             "channel. A subset is named in the par file tag")
    parser.add_argument("--no-average", action="store_true",
                        help="write one correlator per source timeslice "
                             "(_dt_<dt>) instead of their average")
    parser.add_argument("--pairs", choices=("back-to-back", "all"),
                        default="back-to-back",
                        help="all: the pion for every unordered momentum pair, "
                             "one par file per smearing state (--channel is "
                             "ignored)")
    parser.add_argument("--tag",
                        help="hit tag of the fields: hN for N sloppy hits, or "
                             "ama for the AMA hit, sloppy and exact; on the "
                             "output directory and par files (default: h8 "
                             "fields, untagged)")
    widths = [s[1:] or "unsmeared" for s in smearings()]
    parser.add_argument("--width", nargs="+", choices=widths,
                        help="smearing states to generate, each in its own par "
                             "files (default: every state, together)")
    parser.add_argument("--cast-single", action="store_true",
                        help="for FlexibleContractorDenseCast: correlators to "
                             "<out>_single, par files tagged _single")
    parser.add_argument("--traj-start", type=int, default=TRAJ)
    parser.add_argument("--traj-end", type=int,
                        help="exclusive, as trajCounter (default: start + 1)")
    parser.add_argument("--traj-step", type=int, default=20)
    args = parser.parse_args()

    # The tag picks everything: ama is the AMA preset, any hN the production
    # one with that tag. A given hN tag, h8 too, goes on the output directory.
    ama = args.tag == PRESETS["ama"]["tag"]
    preset = dict(PRESETS["ama" if ama else "production"])
    if args.tag is not None and not ama:
        preset["tag"] = args.tag
        preset["out"] += f"_{args.tag}"
    if args.cast_single:
        preset["out"] += "_single"
    trajs = (args.traj_start,
             args.traj_end if args.traj_end is not None else args.traj_start + 1,
             args.traj_step)
    par_dir = Path(config.OUTPUT_ROOT) / "contractor"

    # The job tag names the par file, the job's diskVectorDir, and -- by the
    # submission scripts' convention -- the log. Modifiers trail the momentum.
    suffix = ("" if args.tag is None else f"_{args.tag}") \
        + ("_noavg" if args.no_average else "") + ("_single" if args.cast_single else "")

    smears = smearings() if args.width is None else \
        ["" if w == "unsmeared" else f"_{w}" for w in args.width]
    if args.pairs == "all":
        jobs = [(f"2pt_pion_pairs_{smear[1:] or 'unsmeared'}", pion_pairs(), [smear])
                for smear in smears]
    else:
        channels = CHANNELS if "all" in args.channel else \
            tuple(c for c in CHANNELS if c in args.channel)
        stem = "2pt" if channels == CHANNELS else "2pt_" + "_".join(channels)
        if args.width is None:
            jobs = [(f"{stem}_{mom}", products, smears)
                    for mom, products in momenta(channels)]
        else:
            jobs = [(f"{stem}_{mom}_{smear[1:] or 'unsmeared'}", products, [smear])
                    for mom, products in momenta(channels) for smear in smears]

    for tag, products, smears in jobs:
        build(products, preset, not args.no_average, smears, trajs).write(
            par_dir / f"par.{tag}{suffix}.xml")

    print(f"wrote {len(jobs)} par files to {par_dir}"
          f"   (fields {preset['tag']}, trajectories {trajs[0]}..{trajs[1] - 1} "
          f"step {trajs[2]}, {len(preset['accuracies'])} accuracy(ies))")
    print(f"  meson fields  {preset['base']}/<stem>.@traj@/")
    print(f"  correlators   {config.CONTRACTION_ROOT}/{preset['out']}/")


if __name__ == "__main__":
    main()
