#!/usr/bin/env python
"""
Extra analyses for the paper, from the models round 2 already trained. Nothing is
retrained: the saved heads and checkers are re-run on the cached fingerprints, and every
cut-off is the one each model got on the validation days (80% or 85% recall there).

  dump        Saves the raw material for every later table and figure, per model and per set
              (validation, Sample A, Sample B, vehicle): every detection (recording, start,
              end, score, whether it hit a rumble), every labelled rumble (start, length, best
              score reaching it), per-recording counts at the validation cut-offs, and the
              full precision-recall curve. Folder <out>\\_paper\\raw\\<model>\\.
  ci          95% confidence intervals for recall, precision and false alarms per hour on
              each test set (bootstrap over recording days, or over sites with --cluster site),
              average precision (AP) over all cut-offs, and paired differences between the
              final model and each other model (same resampled days for both).
  ensemble    How many heads and checkers are needed: 1 to 5 AVES heads, 1 to 5 Dasheng
              heads, 1 to 5 of each together, and 1 to 5 EfficientNet checkers on top of the
              10 heads. Several random subsets per size, so each size has a spread.
  fusion      How the two stages' scores are combined: first stage alone, checker alone,
              mean, geometric mean (the final model), product, weighted geometric means, min.
  matching    Sensitivity to the matching rule: ELP's 1% overlap (ours), 10% (Keen et al.
              2017), 50%, and "within 2 s" (the rule of the Hori-Harm comparison).
  breakdown   Per site, per habitat, per year and per rumble length on Sample A and B, and
              the list of missed rumbles (for listening).
  all         All of the above, in that order (each part is skipped if already done; --redo
              to repeat).

On the lab PC, in the environment round2.py runs in, after round2.py has finished:

  python tools\\paper_extras.py all
  python tools\\paper_extras.py ci --elp-days elp_sampleA_42.txt   # also ELP's 42 Sample A days

Results: <out>\\_paper\\paper_extras.md (all tables), one .json per part, and .csv files
for the figures (ensemble_size.csv, fusion.csv, missed_rumbles.csv, ...).
"""
import argparse
import csv
import itertools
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

OUT_NAME = "_paper"
FINAL = "late_ens+efficientnet_b0_x5"
CHECKER = "efficientnet_b0"
# name#i = training run i of a model trained 5 times ("aves#0" is the shipped FruitPunch improved model)
DEFAULT_MODELS = ["aves#0", "aves_ens", "dasheng_ens", "dasheng06b_ens", "late_ens",
                  "late_ens+efficientnet_b0", "late_ens+resnet18_x5", FINAL]
TESTS = [("sampleA", "Sample A"), ("sampleB", "Sample B"), ("vehicle", "Vehicle days")]
SPLITS = [("validation", "Validation")] + TESTS
PARTS = ["dump", "ci", "ensemble", "fusion", "matching", "breakdown"]
BOOT = 2000
SUBSETS = 5             # random subsets per ensemble size
MATCH_RULES = [("ELP 1% overlap (ours)", 0.01, 0.0), ("10% overlap (Keen et al. 2017)", 0.10, 0.0),
               ("50% overlap", 0.50, 0.0), ("Any overlap or within 2 s", 1e-9, 2.0)]
LENGTH_BINS = [(0, 2), (2, 4), (4, 8), (8, 1e9)]


################################################################################
# counting
################################################################################

def site_of(key):
    return os.path.basename(key).split("_")[0]


def year_of(key):
    parts = os.path.basename(key).split("_")
    return parts[1][:4] if len(parts) > 1 and parts[1][:4].isdigit() else "?"


def day_rows(truth, events, files):
    """One row per recording: alarm scores, which alarms hit a rumble, the best score reaching
    each rumble (-inf if none), rumble lengths, hours."""
    import numpy as np
    hours = {(p, k): h for p, k, h in files}
    rows = []
    for d, (t0, t1, _) in truth.days.items():
        s, e, v = events.get(d, (np.zeros(0, int), np.zeros(0, int), np.zeros(0)))
        s, e, v = np.asarray(s), np.asarray(e), np.asarray(v, np.float64)
        hit, best = truth.match(d, s, e, v)
        rows.append(dict(day=d, hours=hours.get(d, 0.0), v=v, hit=np.asarray(hit, bool),
                         best=np.asarray(best, np.float64), length=t1 - t0, start=t0))
    return rows


def counts(rows, cut):
    """Per-day arrays: detections, true detections, rumbles found, rumbles, hours."""
    import numpy as np
    det = np.array([(r["v"] >= cut).sum() for r in rows], float)
    tp = np.array([((r["v"] >= cut) & r["hit"]).sum() for r in rows], float)
    found = np.array([(r["best"] >= cut).sum() for r in rows], float)
    n = np.array([len(r["best"]) for r in rows], float)
    h = np.array([r["hours"] for r in rows], float)
    return np.stack([det, tp, found, n, h], 1)


def metrics(c):
    """c: [..., 5] summed counts -> recall, precision, false alarms per hour."""
    import numpy as np
    det, tp, found, n, h = (c[..., i] for i in range(5))
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(recall=np.where(n > 0, found / np.maximum(n, 1), np.nan),
                    precision=np.where(det > 0, tp / np.maximum(det, 1), np.nan),
                    fp_per_hour=np.where(h > 0, (det - tp) / np.maximum(h, 1e-9), np.nan))


def clusters(rows, how):
    if how == "site":
        names = sorted({site_of(r["day"][1]) for r in rows})
        return [[i for i, r in enumerate(rows) if site_of(r["day"][1]) == s] for s in names]
    return [[i] for i in range(len(rows))]


def boot_index(n_clusters, seed, boot=BOOT):
    import numpy as np
    return np.random.default_rng(seed).integers(0, n_clusters, (boot, n_clusters))


def boot_metrics(c, groups, idx):
    """Bootstrap of the summed counts over clusters -> {metric: array over resamples}."""
    import numpy as np
    g = np.stack([c[ix].sum(0) for ix in groups])            # [clusters, 5]
    return metrics(g[idx].sum(1))                             # [boot, 5] -> metrics


def ci(a):
    import numpy as np
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (float("nan"),) * 2


def event_ap(rows):
    """Average precision over all cut-offs (event level, ELP matching). A rumble no alarm
    reaches can never be found, so the curve stops at the model's maximum recall."""
    import numpy as np
    v = np.concatenate([r["v"] for r in rows]) if rows else np.zeros(0)
    hit = np.concatenate([r["hit"] for r in rows]) if rows else np.zeros(0, bool)
    best = np.concatenate([r["best"] for r in rows]) if rows else np.zeros(0)
    n = len(best)
    if not n or not len(v):
        return float("nan")
    thr = np.unique(v)[::-1]
    sv, sh, sb = np.sort(v), np.sort(v[hit]), np.sort(best)
    det = len(sv) - np.searchsorted(sv, thr)
    tp = len(sh) - np.searchsorted(sh, thr)
    found = len(sb) - np.searchsorted(sb, thr)
    prec = tp / np.maximum(det, 1)
    rec = found / n
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def f3(x, d=3):
    return "-" if x is None or x != x else f"{x:.{d}f}"


def fci(x, lo, hi, d=3):
    return f"{f3(x, d)} [{f3(lo, d)}, {f3(hi, d)}]"


################################################################################
# the lab
################################################################################

class PaperLab(r2.R2):
    def __init__(self, a, pools, w):
        super().__init__(a, pools, w)
        self.paper = os.path.join(a.out, OUT_NAME)
        self._res = {r["name"]: r for r in self.results()}
        self._truth = {}

    def report(self, now):
        try:
            with self.w.open(os.path.join(self.paper, "progress.txt")) as f:
                f.write(f"Progress, updated {time.strftime('%Y-%m-%d %H:%M')}\nNow: {now}\n"
                        f"Running for {fmt_dur(time.time() - self.t0)}. Results so far: paper_extras.md\n")
        except OSError as e:
            log(f"WARNING could not write progress.txt: {e}")
        log(f"PROGRESS: {now}")

    def result(self, name):
        base, _, run = name.partition("#")
        if base not in self._res:
            raise KeyError(f"{base} is not among round 2's results ({sorted(self._res)})")
        return self._res[base], int(run or 0)

    def events(self, name, split):
        r, i = self.result(name)
        evs = self.events_for(r, split)
        return evs[i] if len(evs) > 1 else evs[0]

    def cut(self, name, rec=80):
        r, i = self.result(name)
        ps = r["summary"]["per_seed"]
        at = (ps[i if len(ps) > 1 else 0] or {}).get(f"at_{rec}")
        return None if not at else at["threshold"]

    def truth(self, split, overlap=0.01, pad_s=0.0):
        key = (split, overlap, pad_s)
        if key not in self._truth:
            t = im.Truth(self.pools, self.files(split), overlap=overlap)
            self._truth[key] = PaddedTruth(t, pad_s) if pad_s else t
        return self._truth[key]

    def rows(self, events, split, overlap=0.01, pad_s=0.0):
        return day_rows(self.truth(split, overlap, pad_s), events, self.files(split))

    def save(self, name, obj):
        st.wjson(self.w, os.path.join(self.paper, f"{name}.json"), obj)

    def write_csv(self, name, header, rows):
        with self.w.open(os.path.join(self.paper, name)) as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(rows)


class PaddedTruth:
    """A Truth whose detections count as reaching `pad_s` seconds further on each side."""

    def __init__(self, truth, pad_s):
        self.t, self.pad = truth, pad_s / dc.FRAME_SECONDS
        self.days, self.n, self.hours = truth.days, truth.n, truth.hours

    def match(self, day, starts, ends, scores):
        return self.t.match(day, starts - self.pad, ends + self.pad, scores)


def with_split(lab, split, elp_days):
    """(key, rows filter) for the optional ELP 42-day Sample A."""
    if split != "sampleA_elp":
        return split, None
    return "sampleA", (lambda r: any(os.path.basename(r["day"][1]).startswith(d) for d in elp_days))


################################################################################
# parts
################################################################################

def safe_name(name):
    return name.replace("+", "_plus_").replace("#", "_run")


def part_dump(lab, a):
    """Every detection, every rumble, per-recording counts and the PR curve, per model and set."""
    import numpy as np
    models = a.models or DEFAULT_MODELS
    lines = ["## 0. Raw material saved", "", "Folder `_paper\\raw\\<model>\\`, one set of files per data set:", "",
             "| Model | Set | Recordings | Detections | Rumbles | Cut-off (80% on validation) |", "|---|---|---|---|---|---|"]
    for name in models:
        try:
            lab.result(name)
        except KeyError as e:
            log(f"skipped: {e}")
            continue
        folder = os.path.join("raw", safe_name(name))
        cut80, cut85 = lab.cut(name, 80), lab.cut(name, 85)
        for split, _ in SPLITS:
            lab.report(f"dump: {name} on {split}")
            ev = lab.events(name, split)
            rows = lab.rows(ev, split)
            det, rum, per = [], [], []
            for r in rows:
                (p, k), (s, e, v) = r["day"], ev.get(r["day"], ([], [], []))
                det += [[p, k, f"{x * dc.FRAME_SECONDS:.2f}", f"{(y + 1) * dc.FRAME_SECONDS:.2f}", f"{sc:.6f}", int(h)]
                        for x, y, sc, h in zip(s, e, v, r["hit"])]
                rum += [[p, k, f"{t0:.2f}", f"{ln:.2f}", "" if not np.isfinite(b) else f"{b:.6f}"]
                        for t0, ln, b in zip(r["start"], r["length"], r["best"])]
                for rec, cut in (("80", cut80), ("85", cut85)):
                    if cut is not None:
                        c = counts([r], cut)[0]
                        per.append([p, k, rec, f"{cut:.3f}", f"{r['hours']:.4f}"] + [int(x) for x in c[:4]])
            lab.write_csv(os.path.join(folder, f"{split}_detections.csv"),
                          ["pool", "recording", "start_s", "end_s", "score", "hits_rumble"], det)
            lab.write_csv(os.path.join(folder, f"{split}_rumbles.csv"),
                          ["pool", "recording", "start_s", "length_s", "best_score_reaching_it"], rum)
            lab.write_csv(os.path.join(folder, f"{split}_per_recording.csv"),
                          ["pool", "recording", "recall_target", "cut_off", "hours", "detections",
                           "true_detections", "rumbles_found", "rumbles"], per)
            if not rows:
                lines.append(f"| {name} | {split} | 0 | 0 | 0 | - |")
                continue
            sw = cd.sweep_events(lab.truth(split), ev)
            keys = ["threshold", "detections", "true_detections", "fp", "rumbles_found", "precision", "recall",
                    "fp_per_hour"]
            lab.write_csv(os.path.join(folder, f"{split}_pr_curve.csv"), keys,
                          [[(sw[k][i] if hasattr(sw[k], "__len__") else sw[k]) for k in keys]
                           for i in range(len(sw["threshold"]))])
            lines.append(f"| {name} | {split} | {len(rows)} | {len(det)} | {len(rum)} | {f3(cut80)} |")
    lab.save("dump", {"models": models, "splits": [s for s, _ in SPLITS]})
    return lines + [""]


def part_ci(lab, a):
    import numpy as np
    models = a.models or DEFAULT_MODELS
    sets = list(TESTS) + ([("sampleA_elp", f"Sample A, ELP's {len(a.elp)} days")] if a.elp else [])
    out, lines = {}, []
    idx_cache = {}
    for split, title in sets:
        key, keep = with_split(lab, split, a.elp)
        per_model = {}
        for name in models:
            lab.report(f"ci: {name} on {title}")
            try:
                rows = lab.rows(lab.events(name, key), key)
            except KeyError as e:
                log(f"skipped: {e}")
                continue
            if keep:
                rows = [r for r in rows if keep(r)]
            groups = clusters(rows, a.cluster)
            if (split, len(groups)) not in idx_cache:
                idx_cache[(split, len(groups))] = boot_index(len(groups), a.boot_seed, a.boot)
            idx = idx_cache[(split, len(groups))]
            res = {"ap": event_ap(rows), "days": len(rows), "clusters": len(groups)}
            for rec in (80, 85):
                cut = lab.cut(name, rec)
                if cut is None:
                    continue
                c = counts(rows, cut)
                point = {k: float(v) for k, v in metrics(c.sum(0)).items()}
                bm = boot_metrics(c, groups, idx)
                res[str(rec)] = {"cut": cut, **point, **{f"{k}_ci": ci(bm[k]) for k in bm}}
                per_model.setdefault(name, {})[str(rec)] = bm
            out.setdefault(split, {})[name] = res
        # paired differences against the final model, same resampled days
        if FINAL in per_model:
            for name, bms in per_model.items():
                if name == FINAL:
                    continue
                for rec, bm in bms.items():
                    fb = per_model[FINAL].get(rec)
                    if fb is None:
                        continue
                    d = {}
                    for k in ("recall", "precision", "fp_per_hour"):
                        diff = fb[k] - bm[k]
                        worse = (diff < 0) if k != "fp_per_hour" else (diff > 0)
                        d[k] = {"mean": float(np.nanmean(diff)), "ci": ci(diff),
                                "share_final_worse": float(np.nanmean(worse))}
                    out[split][name].setdefault("vs_final", {})[rec] = d
    lab.save("ci", {"cluster": a.cluster, "boot": a.boot, "models": models, "sets": out})
    unit = "site" if a.cluster == "site" else "recording day"
    lines += [f"## 1. Test results with 95% confidence intervals (bootstrap over {unit}s, {a.boot} resamples)", "",
              "Cut-off: the one each model got on the validation days (80% recall there). AP = average "
              "precision over all cut-offs (event level, ELP's 1% rule; stops at the model's maximum recall).", ""]
    for split, title in sets:
        if split not in out:
            continue
        lines += [f"**{title}**", "", "| Model | Recall | Precision | False alarms per hour | AP | Cut-off |",
                  "|---|---|---|---|---|---|"]
        for name, res in out[split].items():
            m = res.get("80")
            if not m:
                continue
            lines.append(f"| {name} | {fci(m['recall'], *m['recall_ci'])} | {fci(m['precision'], *m['precision_ci'])} | "
                         f"{fci(m['fp_per_hour'], *m['fp_per_hour_ci'])} | {f3(res['ap'])} | {m['cut']:.3f} |")
        lines += ["", f"Paired differences, final model minus the other ({title}, 80% cut-offs). "
                  "\"Final worse\" = share of resamples in which the final model was worse.", "",
                  "| Other model | Recall difference | Final worse | Precision difference | Final worse | "
                  "FA/h difference | Final worse |", "|---|---|---|---|---|---|---|"]
        for name, res in out[split].items():
            d = (res.get("vs_final") or {}).get("80")
            if not d:
                continue
            cells = []
            for k in ("recall", "precision", "fp_per_hour"):
                cells += [fci(d[k]["mean"], *d[k]["ci"]), f"{d[k]['share_final_worse']:.2f}"]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def subsets(n, k, how_many, seed):
    import numpy as np
    allc = list(itertools.combinations(range(n), k))
    if len(allc) <= how_many:
        return allc
    pick = np.random.default_rng(seed + k).choice(len(allc), how_many, replace=False)
    return [allc[i] for i in sorted(pick)]


def mean_probs(runs, idx):
    import numpy as np
    return {d: np.mean([runs[i][d] for i in idx], 0) for d in runs[0]}


def sweep_and_test(lab, val_events, test_events):
    """val_events / test_events[split]: [subset] -> events. Validation summary over subsets and
    the tests at each subset's own 80% cut-off (mean over subsets)."""
    import statistics
    vt = lab.truth("validation")
    sweeps = [cd.sweep_events(vt, ev) for ev in val_events]
    summ = st.summarize(sweeps)
    tests = {}
    for split, evs in test_events.items():
        t = lab.truth(split)
        per = []
        for sw_ev, ps in zip(evs, summ["per_seed"]):
            cut = (ps.get("at_80") or {}).get("threshold")
            if cut is not None:
                per.append(cd.at_cut(cd.sweep_events(t, sw_ev), cut))
        tests[split] = {k: statistics.mean([x[k] for x in per if x[k] == x[k]] or [float("nan")])
                        for k in ("recall", "precision", "fp_per_hour")}
    return summ, tests


def part_ensemble(lab, a):
    import numpy as np
    splits = ["validation"] + [s for s, _ in TESTS]
    heads = {b: {s: lab.base_probs(b, s) for s in splits} for b in ("aves", "dasheng")}
    rules = {"aves": lab.result("aves_ens")[0]["rule"], "dasheng": lab.result("dasheng_ens")[0]["rule"],
             "late": lab.result("late_ens")[0]["rule"]}
    n = len(lab.seeds)
    rows, out = [], []
    for fam, title in (("aves", "AVES heads"), ("dasheng", "Dasheng heads"), ("late", "AVES + Dasheng heads (k each)")):
        for k in range(1, n + 1):
            lab.report(f"ensemble: {title}, {k}")
            evs = {s: [] for s in splits}
            for sub in subsets(n, k, a.subsets, a.boot_seed):
                for s in splits:
                    if fam == "late":
                        pr = mean_probs(heads["aves"][s] + heads["dasheng"][s], list(sub) + [n + i for i in sub])
                    else:
                        pr = mean_probs(heads[fam][s], sub)
                    evs[s].append({d: im.alarms(p, rules[fam]) for d, p in pr.items()})
            summ, tests = sweep_and_test(lab, evs["validation"], {s: evs[s] for s in splits[1:]})
            out.append((title, k, summ, tests))
    # checkers on top of all 10 heads
    lab.report("ensemble: checkers on the 10 heads")
    base = {s: lab.stage_events("late_ens", s, rules["late"])[0] for s in splits}
    cs = {s: lab.checker_scores(CHECKER, s, [base[s]]) for s in splits}
    for m in range(1, n + 1):
        evs = {s: [] for s in splits}
        for sub in subsets(n, m, a.subsets, a.boot_seed):
            for s in splits:
                ev = {}
                for d, (st_, en, v) in base[s].items():
                    pv = np.asarray([np.mean(cs[s][d][(int(x), int(y))][list(sub)]) for x, y in zip(st_, en)])
                    ev[d] = (st_, en, np.sqrt(np.clip(np.asarray(v, float), 0, 1) * pv))
                evs[s].append(ev)
        summ, tests = sweep_and_test(lab, evs["validation"], {s: evs[s] for s in splits[1:]})
        out.append((f"10 heads + {CHECKER} checkers", m, summ, tests))
    lines = ["## 2. Ensemble size", "",
             f"Each size uses up to {a.subsets} random subsets of the 5 trained heads (or checkers); the validation "
             "score is their mean (range in brackets). Alarm rule fixed to the one tuned for the full ensemble. "
             "Tests: each subset at its own 80% validation cut-off, mean over subsets.", "",
             "| Family | Size | Subsets | Validation score | FA/h at 80% | Sample A recall / precision / FA/h | "
             "Sample B recall / precision / FA/h | Vehicle FA/h |", "|---|---|---|---|---|---|---|---|"]
    for title, k, summ, tests in out:
        sc = summ["score"]
        scs = "-" if not sc else f"{sc[0]:.3f} ({sc[1]:.3f}-{sc[2]:.3f})"
        fa80 = summ["fp_at_80"]
        ta, tb, tv = tests.get("sampleA", {}), tests.get("sampleB", {}), tests.get("vehicle", {})
        lines.append(f"| {title} | {k} | {summ['runs']} | {scs} | {f3(fa80 and fa80[0])} | "
                     f"{f3(ta.get('recall'))} / {f3(ta.get('precision'))} / {f3(ta.get('fp_per_hour'))} | "
                     f"{f3(tb.get('recall'))} / {f3(tb.get('precision'))} / {f3(tb.get('fp_per_hour'))} | "
                     f"{f3(tv.get('fp_per_hour'))} |")
        rows.append([title, k, summ["runs"], sc and sc[0], sc and sc[1], sc and sc[2],
                     ta.get("recall"), ta.get("precision"), ta.get("fp_per_hour"),
                     tb.get("recall"), tb.get("precision"), tb.get("fp_per_hour"), tv.get("fp_per_hour")])
    lab.write_csv("ensemble_size.csv", ["family", "size", "subsets", "val_score", "val_score_min", "val_score_max",
                                        "A_recall", "A_precision", "A_fph", "B_recall", "B_precision", "B_fph",
                                        "vehicle_fph"], rows)
    lab.save("ensemble", [{"family": t, "size": k, "summary": s, "tests": te} for t, k, s, te in out])
    return lines + [""]


FUSIONS = [("first stage alone", lambda v, c: v), ("checker alone", lambda v, c: c),
           ("arithmetic mean", lambda v, c: (v + c) / 2), ("geometric mean (final model)", lambda v, c: (v * c) ** 0.5),
           ("product", lambda v, c: v * c), ("weighted geometric mean, 3/4 first stage", lambda v, c: v ** 0.75 * c ** 0.25),
           ("weighted geometric mean, 1/4 first stage", lambda v, c: v ** 0.25 * c ** 0.75),
           ("minimum", lambda v, c: (v + c - abs(v - c)) / 2)]


def part_fusion(lab, a):
    import numpy as np
    splits = ["validation"] + [s for s, _ in TESTS]
    rule = lab.result("late_ens")[0]["rule"]
    base = {s: lab.stage_events("late_ens", s, rule)[0] for s in splits}
    cs = {s: lab.checker_scores(CHECKER, s, [base[s]]) for s in splits}
    out, rows = [], []
    for title, fn in FUSIONS:
        lab.report(f"fusion: {title}")
        evs = {}
        for s in splits:
            ev = {}
            for d, (st_, en, v) in base[s].items():
                v = np.clip(np.asarray(v, float), 0, 1)
                pv = np.asarray([cs[s][d][(int(x), int(y))].mean() for x, y in zip(st_, en)], float)
                ev[d] = (st_, en, fn(v, pv) if len(v) else v)
            evs[s] = [ev]
        summ, tests = sweep_and_test(lab, evs["validation"], {s: evs[s] for s in splits[1:]})
        out.append((title, summ, tests))
    lines = ["## 3. How the two stages' scores are combined", "",
             f"First stage: the 10 heads (late_ens); checker: 5 {CHECKER} averaged. The final model's choice "
             "(geometric mean) was made on the validation days; the tests are shown for every option for transparency.", "",
             "| Combination | Validation score | Max recall | Sample A recall / precision / FA/h | "
             "Sample B recall / precision / FA/h | Vehicle FA/h |", "|---|---|---|---|---|---|"]
    for title, summ, tests in out:
        sc = summ["score"]
        ta, tb, tv = tests.get("sampleA", {}), tests.get("sampleB", {}), tests.get("vehicle", {})
        lines.append(f"| {title} | {f3(sc and sc[0])} | {f3(summ['max_recall'] and summ['max_recall'][0])} | "
                     f"{f3(ta.get('recall'))} / {f3(ta.get('precision'))} / {f3(ta.get('fp_per_hour'))} | "
                     f"{f3(tb.get('recall'))} / {f3(tb.get('precision'))} / {f3(tb.get('fp_per_hour'))} | "
                     f"{f3(tv.get('fp_per_hour'))} |")
        rows.append([title, sc and sc[0], ta.get("recall"), ta.get("precision"), ta.get("fp_per_hour"),
                     tb.get("recall"), tb.get("precision"), tb.get("fp_per_hour"), tv.get("fp_per_hour")])
    lab.write_csv("fusion.csv", ["combination", "val_score", "A_recall", "A_precision", "A_fph",
                                 "B_recall", "B_precision", "B_fph", "vehicle_fph"], rows)
    lab.save("fusion", [{"combination": t, "summary": s, "tests": te} for t, s, te in out])
    return lines + [""]


def part_matching(lab, a):
    models = [FINAL, "late_ens", "aves#0"]
    out = {}
    lines = ["## 4. Sensitivity to the matching rule", "",
             "Same detections and the same validation cut-offs (chosen under ELP's 1% rule); only the rule that "
             "decides whether a detection matches a rumble changes.", "",
             "| Model | Rule | " + " | ".join(f"{t} recall / precision / FA/h" for _, t in TESTS[:2]) + " | Vehicle FA/h |",
             "|---|---|---|---|---|"]
    for name in models:
        cut = lab.cut(name, 80)
        if cut is None:
            continue
        evs = {s: lab.events(name, s) for s, _ in TESTS}
        for title, overlap, pad in MATCH_RULES:
            lab.report(f"matching: {name}, {title}")
            cells = []
            for s, _ in TESTS:
                m = metrics(counts(lab.rows(evs[s], s, overlap, pad), cut).sum(0))
                m = {k: float(v) for k, v in m.items()}
                out.setdefault(name, {}).setdefault(title, {})[s] = m
                cells.append(f"{f3(m['recall'])} / {f3(m['precision'])} / {f3(m['fp_per_hour'])}"
                             if s != "vehicle" else f3(m["fp_per_hour"]))
            lines.append(f"| {name} | {title} | " + " | ".join(cells) + " |")
    lab.save("matching", out)
    return lines + [""]


def part_breakdown(lab, a):
    import numpy as np
    models = [FINAL, "aves#0"]
    groups = {"site": site_of, "year": year_of, "habitat": lambda k: dc.HABITAT.get(site_of(k), "other")}
    out, lines, missed = {}, ["## 5. Breakdown on Sample A + Sample B (80% cut-offs)", ""], []
    for name in models:
        cut = lab.cut(name, 80)
        if cut is None:
            continue
        rows = []
        for s in ("sampleA", "sampleB"):
            lab.report(f"breakdown: {name} on {s}")
            rs = lab.rows(lab.events(name, s), s)
            for r in rs:
                r["set"] = s
            rows += rs
        res = {}
        for g, fn in groups.items():
            byg = {}
            for r in rows:
                byg.setdefault(fn(r["day"][1]), []).append(r)
            res[g] = {k: dict(days=len(v), rumbles=int(sum(len(r["best"]) for r in v)),
                              hours=float(sum(r["hours"] for r in v)),
                              **{m: float(x) for m, x in metrics(counts(v, cut).sum(0)).items()})
                      for k, v in sorted(byg.items())}
        length = np.concatenate([r["length"] for r in rows]) if rows else np.zeros(0)
        best = np.concatenate([r["best"] for r in rows]) if rows else np.zeros(0)
        res["length"] = {f"{lo:g}-{hi:g} s" if hi < 1e8 else f"{lo:g} s or more":
                         dict(rumbles=int(((length >= lo) & (length < hi)).sum()),
                              recall=float((best[(length >= lo) & (length < hi)] >= cut).mean())
                              if ((length >= lo) & (length < hi)).any() else float("nan"))
                         for lo, hi in LENGTH_BINS}
        out[name] = res
        if name == FINAL:
            for r in rows:
                for t0, ln, b in zip(r["start"], r["length"], r["best"]):
                    if b < cut:
                        missed.append([r["set"], r["day"][0], r["day"][1], f"{t0:.2f}", f"{ln:.2f}",
                                       "" if not np.isfinite(b) else f"{b:.4f}"])
    lab.save("breakdown", out)
    lab.write_csv("missed_rumbles.csv", ["set", "pool", "recording", "start_s", "length_s",
                                         "best_score_reaching_it"], missed)
    for g in ("habitat", "year", "length", "site"):
        names = [n for n in models if n in out]
        if not names:
            continue
        keys = sorted({k for n in names for k in out[n][g]})
        if g == "length":
            lines += [f"**Recall by rumble length** ({', '.join(names)})", "",
                      "| Length | Rumbles | " + " | ".join(f"{n} recall" for n in names) + " |",
                      "|---|---|" + "---|" * len(names)]
            for k in keys:
                lines.append(f"| {k} | {out[names[0]][g][k]['rumbles']} | " +
                             " | ".join(f3(out[n][g].get(k, {}).get("recall")) for n in names) + " |")
        else:
            lines += [f"**By {g}**", "", "| " + g.capitalize() + " | Days | Rumbles | " +
                      " | ".join(f"{n} recall / precision / FA/h" for n in names) + " |",
                      "|---|---|---|" + "---|" * len(names)]
            for k in keys:
                r0 = out[names[0]][g].get(k, {})
                lines.append(f"| {k} | {r0.get('days', '-')} | {r0.get('rumbles', '-')} | " + " | ".join(
                    f"{f3(out[n][g].get(k, {}).get('recall'))} / {f3(out[n][g].get(k, {}).get('precision'))} / "
                    f"{f3(out[n][g].get(k, {}).get('fp_per_hour'))}" for n in names) + " |")
        lines.append("")
    lines += [f"Missed rumbles of the final model: {len(missed)}, listed in missed_rumbles.csv for listening.", ""]
    return lines


################################################################################
# main
################################################################################

def write_md(lab, sections):
    head = ["# Extra analyses for the paper", "",
            f"Written {time.strftime('%Y-%m-%d %H:%M')} by tools/paper_extras.py from round 2's saved models. "
            "Nothing here was used to choose the final model.", ""] + \
        ([f"Test recordings left out (faulty labels, see dataset_configs.EXCLUDED_TEST_FILES): "
          + "; ".join(f"{k}: {v}" for k, v in dc.EXCLUDED_TEST_FILES.items()), ""] if dc.EXCLUDED_TEST_FILES else [])
    with lab.w.open(os.path.join(lab.paper, "paper_extras.md")) as f:
        f.write("\n".join(head + [ln for p in PARTS for ln in sections.get(p, [])]) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="?", default="all", choices=["all"] + PARTS)
    p.add_argument("--models", nargs="+", help=f"models for 'ci' (default: {' '.join(DEFAULT_MODELS)})")
    p.add_argument("--cluster", default="day", choices=["day", "site"], help="bootstrap unit for 'ci'")
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--subsets", type=int, default=SUBSETS)
    p.add_argument("--elp-days", help="text file of ELP's Sample A days (nn04a_20180116 ...), for 'ci'")
    p.add_argument("--redo", action="store_true", help="repeat parts already done")
    p.add_argument("--source", default=dc.DEFAULT_SOURCE)
    p.add_argument("--out", help="the Configurations folder (default <source>\\Configurations)")
    p.add_argument("--cache", help="the AVES cache (default <out>\\_embedding_cache)")
    p.add_argument("--seeds", type=int, default=st.SEEDS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fake-embedder", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.out = a.out or os.path.join(a.source, "Configurations")
    a.cache = a.cache or os.path.join(a.out, "_embedding_cache")
    a.archs, a.skip = r2.ARCHS, []
    a.elp = open(a.elp_days).read().split() if a.elp_days else []
    im.keep_awake()
    root = dc.find_dataset_root(a.source)
    paper = os.path.join(a.out, OUT_NAME)
    # round 2's folder is writable only so that spectrogram cuts of new alarms can be added to its store
    w = dc.Writer([paper, os.path.join(a.out, r2.ROOT_NAME)],
                  [dc.ORIGINAL_DATA, os.path.join(root, "Training"), os.path.join(root, "Testing")])
    w.makedirs(paper)
    stdout = sys.stdout
    sys.stdout = dc.Tee(w.check(os.path.join(paper, "run_log.txt")))
    try:
        pools = dc.load_pools(root)
        lab = PaperLab(a, pools, w)
        if FINAL not in lab._res:
            sys.exit(f"round 2's final model {FINAL} has no results yet: run round2.py first")
        done = lab.jload(os.path.join(paper, "sections.json")) or {}
        if done.get("_excluded_tests", []) != dc.excluded_signature():
            log(f"test recordings left out changed to {dc.excluded_signature()}: every part is redone")
            done = {}
        done["_excluded_tests"] = dc.excluded_signature()
        todo = PARTS if a.part == "all" else [a.part]
        fns = dict(dump=part_dump, ci=part_ci, ensemble=part_ensemble, fusion=part_fusion, matching=part_matching,
                   breakdown=part_breakdown)
        for part in todo:
            if part in done and not a.redo and a.part == "all":
                log(f"{part}: already done (--redo to repeat)")
                continue
            t0 = time.time()
            try:
                done[part] = fns[part](lab, a)
            except Exception:
                r2.record_failure(lab, f"paper_extras {part}")
                continue
            log(f"{part}: done in {fmt_dur(time.time() - t0)}")
            st.wjson(w, os.path.join(paper, "sections.json"), done)
            write_md(lab, done)
        lab.report("finished")
    finally:
        sys.stdout = stdout


if __name__ == "__main__":
    main()
