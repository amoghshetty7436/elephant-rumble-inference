#!/usr/bin/env python
"""
Two studies of the training data, on the first stage (AVES + Dasheng heads averaged):

  size    How much labelled data does the detector need? The same heads trained on 25% and
          50% of the training days (a fixed random choice; the 25% days are inside the 50%),
          next to the same heads trained on all of them (round 2's own heads).
  sites   Does it work at sites it never heard? The training sites are split into 3 groups
          of about the same number of days; for each group the heads are trained without any
          day from those sites (training and early-stopping days), then scored on the
          validation and test days recorded at those sites, next to round 2's heads scored
          on the same days.

Every condition uses round 2's recipe, seeds 0..N-1 (N = --seeds, default 2 heads per
encoder, so 4 heads), round 2's late_ens alarm rule, and cut-offs set on all validation days
(80% and 85% recall). Noise clips (no elephants) are kept in every condition. The reference
("full") is round 2's heads with the same seeds, so only the training days differ.

Commands (lab PC, the environment round2.py ran in, after round2.py has finished):

  python tools\\data_studies.py                 # everything, resumes if stopped
  python tools\\data_studies.py --only size     # one study
  python tools\\data_studies.py summary         # the tables from what is done

Writes <out>\\_data_study\\<condition>\\ (heads, results.json, curves, run log) and
<out>\\_paper\\data_study.md / data_study.json.
"""
import argparse
import copy
import hashlib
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

ROOT_NAME = "_data_study"
STAGE = "late_ens"
SIZES = [0.25, 0.5]
SITE_GROUPS = 3
SEEDS = 2
SPLITS = ["validation"] + [k for k, _ in r2.TEST_SETS]


def site_of(key):
    return os.path.basename(key).split("_")[0]


def frac_of(key):
    """A fixed number in [0, 1) per recording, the same on every computer."""
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 10**6 / 10**6


def site_groups(days, k=SITE_GROUPS):
    """Training sites in k groups of about equal days (largest site first, to the smallest group)."""
    n = {}
    for _, key in days:
        n[site_of(key)] = n.get(site_of(key), 0) + 1
    groups = [[] for _ in range(k)]
    size = [0] * k
    for s in sorted(n, key=lambda s: (-n[s], s)):
        i = size.index(min(size))
        groups[i].append(s)
        size[i] += n[s]
    return [sorted(g) for g in groups]


def conditions(lab, only):
    days = lab.train_days() + sorted(lab.lab.heldout)
    out = [("full", None)]
    if only in (None, "size"):
        out += [(f"size{int(f * 100)}", ("size", f)) for f in SIZES]
    if only in (None, "sites"):
        out += [(f"sites{i}", ("sites", g)) for i, g in enumerate(site_groups(days)) if g]
    return out


def keep(cond, p, k):
    if cond is None or p == "noise":
        return True
    kind, v = cond
    return frac_of(k) < v if kind == "size" else site_of(k) not in v


class DataLab(r2.R2):
    def __init__(self, a, pools, w, name, cond):
        super().__init__(a, pools, w)
        self.r2root = self.root
        self.name, self.cond = name, cond
        self.root = os.path.join(a.out, ROOT_NAME, name)

    def report(self, now):
        try:
            with self.w.open(os.path.join(self.root, "progress.txt")) as f:
                f.write(f"Progress, updated {time.strftime('%Y-%m-%d %H:%M')}\nNow: {now}\n"
                        f"Running for {fmt_dur(time.time() - self.t0)}.\n")
        except OSError as e:
            log(f"WARNING could not write progress.txt: {e}")
        log(f"PROGRESS: {now}")

    def base_models(self, base):
        import torch
        if self.cond is None or base not in ("aves", "dasheng"):
            return super().base_models(base)
        if base not in self._models:
            ms = []
            for s in self.seeds:
                m = cd.make_ctx_model(self.src[base].dim, self.base_spec["ctx"])
                m.load_state_dict(torch.load(os.path.join(self.dir(base), f"model_seed{s}.pth"), map_location="cpu"))
                ms.append(m.eval().to(self.device))
            self._models[base] = ms
        return self._models[base]

    def train_base(self, base):
        """round 2's training of one encoder's heads, on the condition's days only."""
        cfg0, held0 = self.lab.cfg, self.lab.heldout
        cfg = copy.deepcopy(cfg0)
        cfg["train"] = {p: [k for k in ks if keep(self.cond, p, k)] for p, ks in cfg["train"].items()}
        self.lab.cfg = cfg
        self.lab.heldout = {(p, k) for p, k in held0 if keep(self.cond, p, k)}
        try:
            n = sum(len(v) for p, v in cfg["train"].items() if p != "noise")
            log(f"{self.name} {base}: {n} training days (of {sum(len(v) for p, v in cfg0['train'].items() if p != 'noise')}), "
                f"{len(self.lab.heldout)} early-stopping days")
            super().train_base(base)
        finally:
            self.lab.cfg, self.lab.heldout = cfg0, held0


def evaluate(lab, rule, groups):
    """Validation sweep, cut-offs, then every split (whole, and restricted to each site group)."""
    import numpy as np
    files = {s: lab.files(s) for s in SPLITS}
    truth = im.Truth(lab.pools, files["validation"])
    ev = {s: lab.stage_events(STAGE, s, rule)[0] for s in SPLITS if files[s]}
    sw = cd.sweep_events(truth, ev["validation"])
    summ = st.summarize([sw])
    im.write_curve(lab.w, lab.root, lab.name, [sw])
    cuts = {rec: (summ["per_seed"][0].get(f"at_{rec}") or {}).get("threshold") for rec in (80, 85)}

    def score(split, fs):
        if not fs:
            return None
        keys = {(p, k) for p, k, _ in fs}
        t = im.Truth(lab.pools, fs)
        sub = {d: v for d, v in ev[split].items() if d in keys}
        if not sub:
            return None
        s = cd.sweep_events(t, sub)
        res = {"days": len(fs), "hours": round(sum(h for *_, h in fs), 2), "rumbles": int(t.n)}
        for rec, c in cuts.items():
            res[str(rec)] = None if c is None else cd.at_cut(s, c)
        valid = s["recall"][np.isfinite(s["recall"])]
        res["max_recall"] = float(valid.max()) if len(valid) else None
        return res

    out = {"name": lab.name, "seeds": lab.seeds, "rule": rule, "validation": summ,
           "cuts": cuts, "sets": {}, "by_site_group": {}}
    for s in SPLITS:
        if s in ev:
            out["sets"][s] = score(s, files[s])
            for i, g in enumerate(groups):
                out["by_site_group"].setdefault(str(i), {})[s] = score(s, [f for f in files[s] if site_of(f[1]) in g])
    return out


def run_condition(a, pools, root, name, cond, groups, rule):
    me = os.path.join(a.out, ROOT_NAME, name)
    rp = os.path.join(me, "results.json")
    if os.path.exists(rp) and json.load(open(rp)).get("excluded_tests", []) == dc.excluded_signature():
        log(f"{name}: done before")
        return
    forbidden = [dc.ORIGINAL_DATA, os.path.join(root, "Training"), os.path.join(root, "Testing")]
    w = dc.Writer([me], forbidden)
    w.makedirs(me)
    stdout = sys.stdout
    sys.stdout = dc.Tee(w.check(os.path.join(me, "run_log.txt")))
    lab = None
    try:
        lab = DataLab(a, pools, w, name, cond)
        t0 = time.time()
        if cond is not None:
            for base in ("aves", "dasheng"):
                lab.train_base(base)
        lab.report(f"{name}: scoring")
        res = evaluate(lab, rule, groups)
        res["condition"] = None if cond is None else {"kind": cond[0], "value": cond[1]}
        res["minutes"] = round((time.time() - t0) / 60, 1)
        res["excluded_tests"] = dc.excluded_signature()
        for base in ("aves", "dasheng"):
            tj = os.path.join(lab.dir(base), "training.json")
            if cond is not None and os.path.exists(tj):
                res[f"{base}_training"] = json.load(open(tj)).get("data")
        st.wjson(w, os.path.join(me, "results.json"), res)
        lab.report("finished")
    except Exception:
        if lab is not None:
            r2.record_failure(lab, name)
        else:
            raise
    finally:
        sys.stdout = stdout


def fmt(m):
    return "-" if not m else f"{m['recall']:.3f} / {m['precision']:.3f} / {m['fp_per_hour']:.2f}"


def cmd_summary(a, w):
    base = os.path.join(a.out, ROOT_NAME)
    res = {}
    if os.path.isdir(base):
        for n in sorted(os.listdir(base)):
            p = os.path.join(base, n, "results.json")
            if os.path.exists(p):
                res[n] = json.load(open(p))
    full = res.get("full")
    lines = ["# Training-data studies", "",
             f"Written {time.strftime('%Y-%m-%d %H:%M')} by tools/data_studies.py. First stage only: "
             f"{a.seeds} AVES + {a.seeds} Dasheng heads averaged, round 2's recipe and {STAGE} alarm rule; "
             "cut-offs at 80% recall on all validation days. Cells: recall / precision / FA per hour.", "",
             "## How much labelled data", "",
             "| Training days | Validation score | Sample A | Sample B | Vehicle days |", "|---|---|---|---|---|"]

    def val(r):
        sc = r["validation"]["score"]
        return "-" if not sc else f"{sc[0]:.3f}"

    for n, label in [("size25", "25%"), ("size50", "50%"), ("full", "all (round 2's heads)")]:
        r = res.get(n)
        if r:
            c = lambda k: fmt(((r["sets"].get(k)) or {}).get("80"))  # noqa: E731
            lines.append(f"| {label} | {val(r)} | {c('sampleA')} | {c('sampleB')} | {c('vehicle')} |")
    lines += ["", "## Sites the detector never heard", "",
              "Each row: the days recorded at one group of training sites. 'Without' = heads trained with no day "
              "from those sites; 'with' = round 2's heads on the same days.", "",
              "| Sites left out | Set | Days | Rumbles | Without the sites | With the sites |", "|---|---|---|---|---|---|"]
    for n in sorted(k for k in res if k.startswith("sites")):
        r, g = res[n], n[len("sites"):]
        sites = ", ".join(r["condition"]["value"]) if r.get("condition") else "?"
        for s in SPLITS:
            mine = (r["by_site_group"].get(g) or {}).get(s)
            ref = ((full or {}).get("by_site_group", {}).get(g) or {}).get(s)
            if not mine:
                continue
            lines.append(f"| {sites} | {s} | {mine['days']} | {mine['rumbles']} | {fmt(mine.get('80'))} | "
                         f"{fmt((ref or {}).get('80'))} |")
    with w.open(os.path.join(a.out, "_paper", "data_study.md")) as f:
        f.write("\n".join(lines) + "\n")
    st.wjson(w, os.path.join(a.out, "_paper", "data_study.json"), res)
    print("\n".join(lines))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", nargs="?", default="run", choices=["run", "summary"])
    p.add_argument("--only", choices=["size", "sites"])
    p.add_argument("--source", default=dc.DEFAULT_SOURCE)
    p.add_argument("--out", help="the Configurations folder (default <source>\\Configurations)")
    p.add_argument("--cache", help="the AVES cache (default <out>\\_embedding_cache)")
    p.add_argument("--seeds", type=int, default=SEEDS, help="heads per encoder (seeds 0..N-1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fake-embedder", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.out = a.out or os.path.join(a.source, "Configurations")
    a.cache = a.cache or os.path.join(a.out, "_embedding_cache")
    a.archs, a.skip = [], []
    root = dc.find_dataset_root(a.source)
    paper_w = dc.Writer([os.path.join(a.out, "_paper")], [dc.ORIGINAL_DATA])
    if a.step == "summary":
        return cmd_summary(a, paper_w)
    im.keep_awake()
    pools = dc.load_pools(root)
    rj = os.path.join(a.out, r2.ROOT_NAME, STAGE, "results.json")
    if not os.path.exists(rj):
        sys.exit(f"round 2's {STAGE} result is missing: run round2.py first")
    rule = json.load(open(rj))["rule"]
    probe = DataLab(a, pools, dc.Writer([os.path.join(a.out, ROOT_NAME)], [dc.ORIGINAL_DATA]), "probe", None)
    conds = conditions(probe, a.only)
    groups = [c[1] for _, c in conds if c and c[0] == "sites"] or \
        site_groups(probe.train_days() + sorted(probe.lab.heldout))
    log(f"site groups: {groups}")
    for name, cond in conds:
        run_condition(a, pools, root, name, cond, groups, rule)
    cmd_summary(a, paper_w)


if __name__ == "__main__":
    main()
