#!/usr/bin/env python
"""
Checker window length: does the checker need 32 s of spectrogram, or would less or more do?

The final model's checker (5 EfficientNet-B0 networks) looks at a 32 s low-pitch spectrogram
around each alarm. 32 s was never compared with anything. This script trains the same 5
checkers, on the same alarms, with the same seeds and recipe, at other window lengths, and
scores late_ens + checkers exactly as round 2 did:

  16 s, 24 s, 48 s, 64 s   (32 s is round 2's final model, the reference)

Only the window changes. Each cut is stored 8 s longer than used (4 s each side), as in
round 2, so training shifts the window by up to +/- 4 s at every length.

Commands (lab PC, the environment round2.py ran in, after round2.py has finished):

  python tools\\checker_window.py                  # every length, resumes if stopped
  python tools\\checker_window.py --lengths 16 64  # only some
  python tools\\checker_window.py summary          # the table from what is done

Writes <out>\\_checker_window\\<L>s\\ (checkers, validation result, tests, run log) and
<out>\\_paper\\checker_window.md / checker_window.json. Reads round 2's first stages and fold
models; writes nothing in round 2's folder.
"""
import argparse
import json
import os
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
STAGE = "late_ens"
FINAL = f"{STAGE}+{ARCH}_x5"
LENGTHS = [16, 24, 48, 64]
REFERENCE = 32
MARGIN = 8.0                 # stored seconds beyond the used window (round 2: 40 s stored, 32 used)
ROOT_NAME = "_checker_window"
OWN = ("checkers", "checked")


def set_length(length):
    cd.VER_USE_S = float(length)
    cd.VER_CUT_S = float(length) + MARGIN


class WindowLab(r2.R2):
    """Round 2's lab whose checkers (and cuts) live in their own folder; everything else
    (first stages, their validation results, fold models) is read from round 2."""

    def __init__(self, a, pools, w, length):
        super().__init__(a, pools, w)
        self.r2root = self.root
        self.root = os.path.join(a.out, ROOT_NAME, f"{length}s")
        self.length = length
        self.archs = [ARCH]
        self.cuts = r2.CutStore(self, os.path.join(self.root, "cuts"))

    def dir(self, name):
        return os.path.join(self.root if name in OWN else self.r2root, name)

    def report(self, now):
        try:
            with self.w.open(os.path.join(self.root, "progress.txt")) as f:
                f.write(f"Progress, updated {time.strftime('%Y-%m-%d %H:%M')}\nNow: {now}\n"
                        f"Running for {fmt_dur(time.time() - self.t0)}.\n")
        except OSError as e:
            log(f"WARNING could not write progress.txt: {e}")
        log(f"PROGRESS: {now}")

    def results(self):
        p = os.path.join(self.dir("checked"), f"{FINAL}.json")
        r = self.jload(p)
        return [r] if r else []


def run_length(a, pools, root, length):
    me = os.path.join(a.out, ROOT_NAME, f"{length}s")
    forbidden = [dc.ORIGINAL_DATA, os.path.join(root, "Training"), os.path.join(root, "Testing")]
    w = dc.Writer([me], forbidden)
    w.makedirs(me)
    set_length(length)
    stdout = sys.stdout
    sys.stdout = dc.Tee(w.check(os.path.join(me, "run_log.txt")))
    try:
        lab = WindowLab(a, pools, w, length)
        log(f"checker window {length} s (cuts {cd.VER_CUT_S:.0f} s): writing to {lab.root}")
        t0 = time.time()
        if not os.path.exists(os.path.join(lab.r2root, STAGE, "results.json")):
            sys.exit(f"round 2's {STAGE} result is missing: run round2.py first")
        if r2.safe(lab, f"{ARCH} {length}s training", lab.train_checkers, ARCH) is not None or lab.checker_trained(ARCH):
            r2.safe(lab, f"{FINAL} {length}s validation", lab.evaluate_checked, STAGE, ARCH, True)
        lab.report(f"validation done in {fmt_dur(time.time() - t0)}; scoring the tests")
        r2.cmd_final(lab)
        lab.report("finished")
    finally:
        sys.stdout = stdout
        set_length(REFERENCE)


def load(folder):
    """(validation result, test result) of late_ens + checkers in a round-2-like folder."""
    p = os.path.join(folder, "checked", f"{FINAL}.json")
    if not os.path.exists(p):
        return None, None
    v = json.load(open(p))
    f = os.path.join(folder, "final.json")
    t = (json.load(open(f)).get(FINAL) or {}).get("sets") if os.path.exists(f) else None
    return v, t


def cmd_summary(a, w):
    rows = [(REFERENCE, os.path.join(a.out, r2.ROOT_NAME))]
    rows += [(L, os.path.join(a.out, ROOT_NAME, f"{L}s")) for L in sorted(set(LENGTHS + (a.lengths or [])))]
    fmt = lambda m: "-" if not m else f"{m['recall']:.3f} / {m['precision']:.3f} / {m['fp_per_hour']:.2f}"  # noqa: E731
    lines = ["# Checker window length", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M')} by tools/checker_window.py. late_ens + 5 {ARCH} checkers, "
             "same alarms, seeds and recipe; only the seconds of spectrogram each checker sees change. "
             f"{REFERENCE} s is round 2's final model. Validation score: mean FA/h at 80% and 85% recall (lower is "
             "better). Tests at the validation 80% cut-off: recall / precision / FA per hour.", "",
             "| Window | Validation score | FA/h at 80% | at 85% | Scores | Sample A | Sample B | Vehicle days |",
             "|---|---|---|---|---|---|---|---|"]
    out = {}
    for L, folder in rows:
        v, t = load(folder)
        if not v:
            lines.append(f"| {L} s | not run | | | | | | |")
            continue
        s = v["summary"]
        cell = lambda k: fmt(((t or {}).get(k) or {}).get("80", {}).get("mean"))  # noqa: E731
        sc = s["score"][0] if s["score"] else None
        fp = lambda k: "-" if not s[k] else f"{s[k][0]:.3f}"  # noqa: E731
        lines.append(f"| {L} s{' (final)' if L == REFERENCE else ''} | {'-' if sc is None else f'{sc:.3f}'} | "
                     f"{fp('fp_at_80')} | {fp('fp_at_85')} | {v['combine']} | "
                     f"{cell('sampleA')} | {cell('sampleB')} | {cell('vehicle')} |")
        out[str(L)] = {"validation": s, "combine": v["combine"], "tests": t}
    path = os.path.join(a.out, "_paper", "checker_window.md")
    with w.open(path) as f:
        f.write("\n".join(lines) + "\n")
    st.wjson(w, os.path.join(a.out, "_paper", "checker_window.json"), out)
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", nargs="?", default="run", choices=["run", "summary"])
    p.add_argument("--lengths", type=int, nargs="+", help=f"seconds (default {LENGTHS})")
    p.add_argument("--source", default=dc.DEFAULT_SOURCE)
    p.add_argument("--out", help="the Configurations folder (default <source>\\Configurations)")
    p.add_argument("--cache", help="the AVES cache (default <out>\\_embedding_cache)")
    p.add_argument("--seeds", type=int, default=st.SEEDS)
    p.add_argument("--seed", type=int, default=0, help="round 2's seeds, so only the window differs")
    p.add_argument("--fake-embedder", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.out = a.out or os.path.join(a.source, "Configurations")
    a.cache = a.cache or os.path.join(a.out, "_embedding_cache")
    a.archs, a.skip = [ARCH], []
    root = dc.find_dataset_root(a.source)
    if a.step == "summary":
        w = dc.Writer([os.path.join(a.out, "_paper")], [dc.ORIGINAL_DATA])
        return cmd_summary(a, w)
    im.keep_awake()
    pools = dc.load_pools(root)
    for L in a.lengths or LENGTHS:
        if L == REFERENCE:
            log(f"{L} s is round 2's final model: nothing to train")
            continue
        run_length(a, pools, root, L)
    w = dc.Writer([os.path.join(a.out, "_paper")], [dc.ORIGINAL_DATA])
    cmd_summary(a, w)


if __name__ == "__main__":
    main()
