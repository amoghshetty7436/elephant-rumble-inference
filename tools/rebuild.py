#!/usr/bin/env python
"""
Rebuild the final model from scratch with new random seeds, to measure how much its
results move from one build to the next (round 2 built it once, so it has no spread).

One rebuild repeats round 2's recipe exactly, only with other seeds:
  1. 5 AVES heads and 5 Dasheng heads, trained like the final model (seeds S..S+4; the
     random sampling of training frames uses seed S too)
  2. their validation scores: aves, dasheng (5 runs each, round 1's rules), aves_ens,
     dasheng_ens and late_ens (the 10 heads averaged; each _ens rule tuned on validation)
  3. new fold first stages (AVES and Dasheng, each trained without one half of the training
     days, seed S) whose false alarms train the checkers
  4. 5 EfficientNet-B0 checkers (seeds S..S+4)
  5. late_ens + the 5 checkers averaged, scores combined as chosen on validation
  6. the tests (Sample A, Sample B, vehicle days) once, at the validation cut-offs

Commands (lab PC, the environment round2.py runs in, after round2.py has finished):

  python tools\\rebuild.py --seed 10      # first rebuild  -> <out>\\_rebuild_seed10
  python tools\\rebuild.py --seed 20      # second rebuild -> <out>\\_rebuild_seed20
  python tools\\rebuild.py summary        # round 2 and every rebuild side by side
                                           -> <out>\\_paper\\rebuilds.md

Each rebuild resumes if stopped (finished heads, checkers and scores are kept). The
spectrogram cuts round 2 already made are reused from round 2's folder; new cuts are
added to it.
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import candidates as cd  # noqa: E402
import dataset_configs as dc  # noqa: E402
import improve as im  # noqa: E402
import round2 as r2  # noqa: E402
import study as st  # noqa: E402
from dataset_configs import log, fmt_dur  # noqa: E402

ARCH = "efficientnet_b0"
STAGES = ["aves", "dasheng", "aves_ens", "dasheng_ens", "late_ens"]
FINAL = f"late_ens+{ARCH}_x5"
SUMMARY_ROWS = ["aves", "dasheng", "aves_ens", "dasheng_ens", "late_ens", FINAL]


def root_of(out, seed):
    return os.path.join(out, f"_rebuild_seed{seed}")


class RebuildLab(r2.R2):
    """Round 2's lab with its own folder, new seeds and freshly trained AVES and Dasheng heads."""

    def __init__(self, a, pools, w):
        super().__init__(a, pools, w)          # reads round 1 and round 2's settings; cuts stay in _round2
        self.root = root_of(a.out, a.seed)
        self.archs = [ARCH]

    def report(self, now):
        try:
            with self.w.open(os.path.join(self.root, "progress.txt")) as f:
                f.write(f"Progress, updated {time.strftime('%Y-%m-%d %H:%M')}\nNow: {now}\n"
                        f"Running for {fmt_dur(time.time() - self.t0)}. Results so far: round2.md\n")
        except OSError as e:
            log(f"WARNING could not write progress.txt: {e}")
        log(f"PROGRESS: {now}")

    def base_models(self, base):
        import torch
        if base not in ("aves", "dasheng"):
            return super().base_models(base)
        if base not in self._models:
            ms = []
            for s in self.seeds:
                m = cd.make_ctx_model(self.src[base].dim, self.base_spec["ctx"])
                m.load_state_dict(torch.load(os.path.join(self.dir(base), f"model_seed{s}.pth"), map_location="cpu"))
                ms.append(m.eval().to(self.device))
            self._models[base] = ms
        return self._models[base]

    def fold_models(self, base):
        """round2.R2.fold_models without its shortcut to round 1's AVES folds: new seed, new folds models."""
        import copy
        import torch
        fold = self.fold_split()
        ms = []
        for f in (0, 1):
            path = os.path.join(self.dir("folds"), f"{base}_fold{f}.pth")
            if not os.path.exists(path):
                self.report(f"checkers: {base} first stage trained without half {f} of the training days")
                cfg0 = self.lab.cfg
                cfg = copy.deepcopy(cfg0)
                for p in cfg["train"]:
                    if p != "noise":
                        cfg["train"][p] = [k for k in cfg["train"][p] if fold.get((p, k), 1 - f) != f]
                self.lab.cfg = cfg
                try:
                    bank, win, y, ho_w, ho_y, _ = cd.build_sets(self, self.base_spec, self.src[base])
                finally:
                    self.lab.cfg = cfg0
                with self.w.open(os.path.join(self.dir("folds"), "training_log.txt"), "a") as logf:
                    m, _ = cd.train_windows(bank, win, y, ho_w, ho_y,
                                            lambda: cd.make_ctx_model(self.src[base].dim, self.base_spec["ctx"]),
                                            self.seeds[0], logf, self.device)
                del bank, win, y
                st.tsave(self.w, path, m.state_dict())
            m = cd.make_ctx_model(self.src[base].dim, self.base_spec["ctx"])
            m.load_state_dict(torch.load(path, map_location="cpu"))
            ms.append(m.eval().to(self.device))
        return ms, fold


def cmd_build(lab):
    t0 = time.time()
    for base in ("aves", "dasheng"):
        r2.safe(lab, f"{base} training", lab.train_base, base)
    for s in STAGES:
        b = s.replace("_ens", "")
        if b in ("aves", "dasheng") and not lab.trained(b):
            continue
        if s == "late_ens" and not (lab.trained("aves") and lab.trained("dasheng")):
            continue
        r2.safe(lab, f"{s} validation", lab.evaluate_stage, s)
        r2.write_report(lab)
    if r2.safe(lab, f"{ARCH} training", lab.train_checkers, ARCH) is not None or lab.checker_trained(ARCH):
        r2.safe(lab, f"{FINAL} validation", lab.evaluate_checked, "late_ens", ARCH, True)
        r2.write_report(lab)
    lab.report(f"validation done in {fmt_dur(time.time() - t0)}; scoring the tests")
    r2.cmd_final(lab)


################################################################################
# summary over builds
################################################################################

def load_build(folder):
    """{name: {"val": score, "tests": {set: {metric: mean over runs at 80%}}}} of one build."""
    import json
    out = {}
    fin = {}
    p = os.path.join(folder, "final.json")
    if os.path.exists(p):
        fin = json.load(open(p))
    for name in SUMMARY_ROWS:
        rp = os.path.join(folder, name, "results.json") if "+" not in name else \
            os.path.join(folder, "checked", f"{name}.json")
        if not os.path.exists(rp):
            continue
        r = json.load(open(rp))
        sc = r["summary"]["score"]
        sets = (fin.get(name) or {}).get("sets") or {}
        out[name] = {"val": sc and sc[0], "tests": {k: (v.get("80") or {}).get("mean") for k, v in sets.items()}}
    return out


def spread(vals):
    v = [x for x in vals if x is not None and x == x]
    if not v:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.3f}"
    return f"{statistics.mean(v):.3f} ({min(v):.3f}-{max(v):.3f})"


def cmd_summary(a, w):
    builds = [("round 2 (seeds 0-4)", os.path.join(a.out, r2.ROOT_NAME))]
    for n in sorted(os.listdir(a.out)):
        if n.startswith("_rebuild_seed") and os.path.isdir(os.path.join(a.out, n)):
            s = int(n[len("_rebuild_seed"):])
            builds.append((f"rebuild (seeds {s}-{s + a.seeds - 1})", os.path.join(a.out, n)))
    data = [(t, load_build(f)) for t, f in builds]
    lines = ["# The final model and its parts, rebuilt with new seeds", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M')} by tools/rebuild.py summary. Builds: " +
             ", ".join(t for t, _ in data) + ".", "",
             "Each cell: mean over builds (lowest-highest). For aves and dasheng (5 single heads per build) a build's "
             "value is already the mean of its 5 runs. Tests at each build's 80% validation cut-off.", "",
             "| Model | Builds | Validation score | Sample A recall | Sample A precision | Sample A FA/h | "
             "Sample B recall | Sample B precision | Sample B FA/h | Vehicle FA/h |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in SUMMARY_ROWS:
        got = [b[name] for _, b in data if name in b]
        if not got:
            continue

        def col(s, m):
            return spread([((g["tests"].get(s) or {}).get(m)) for g in got])
        lines.append(f"| {name} | {len(got)} | {spread([g['val'] for g in got])} | {col('sampleA', 'recall')} | "
                     f"{col('sampleA', 'precision')} | {col('sampleA', 'fp_per_hour')} | {col('sampleB', 'recall')} | "
                     f"{col('sampleB', 'precision')} | {col('sampleB', 'fp_per_hour')} | {col('vehicle', 'fp_per_hour')} |")
    lines += ["", "Per build:", ""]
    for t, b in data:
        lines.append(f"- {t}: " + ", ".join(f"{n} {b[n]['val']:.3f}" for n in SUMMARY_ROWS if n in b and b[n]["val"]))
    path = os.path.join(a.out, "_paper", "rebuilds.md")
    with w.open(path) as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", nargs="?", default="build", choices=["build", "summary"])
    p.add_argument("--source", default=dc.DEFAULT_SOURCE)
    p.add_argument("--out", help="the Configurations folder (default <source>\\Configurations)")
    p.add_argument("--cache", help="the AVES cache (default <out>\\_embedding_cache)")
    p.add_argument("--seeds", type=int, default=st.SEEDS)
    p.add_argument("--seed", type=int, default=10, help="first seed of this rebuild (round 2 used 0)")
    p.add_argument("--fake-embedder", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.out = a.out or os.path.join(a.source, "Configurations")
    a.cache = a.cache or os.path.join(a.out, "_embedding_cache")
    a.archs, a.skip = [ARCH], []
    root = dc.find_dataset_root(a.source)
    forbidden = [dc.ORIGINAL_DATA, os.path.join(root, "Training"), os.path.join(root, "Testing")]
    if a.step == "summary":
        w = dc.Writer([os.path.join(a.out, "_paper")], forbidden)
        return cmd_summary(a, w)
    if a.seed < a.seeds:
        sys.exit(f"--seed {a.seed} overlaps round 2's seeds 0-{a.seeds - 1}: use 10, 20, ...")
    im.keep_awake()
    me = root_of(a.out, a.seed)
    # round 2's folder is writable only so that new spectrogram cuts can be added to its store
    w = dc.Writer([me, os.path.join(a.out, r2.ROOT_NAME)], forbidden)
    w.makedirs(me)
    stdout = sys.stdout
    sys.stdout = dc.Tee(w.check(os.path.join(me, "run_log.txt")))
    try:
        pools = dc.load_pools(root)
        lab = RebuildLab(a, pools, w)
        log(f"rebuild with seeds {lab.seeds}: writing to {lab.root}")
        cmd_build(lab)
        lab.report("finished")
    finally:
        sys.stdout = stdout


if __name__ == "__main__":
    main()
