#!/usr/bin/env python
"""
Score Rumble Detector results on recordings that analysts labelled only for some hours, such as
the four Dzanga days FruitPunch tested on (Testing\\Sounds\\RumbleOverlap, tables
Testing\\Truth_Tables\\RumbleOverlap\\dzan_<date>_hele_<HH>-<HH>hr_ok.txt).

Each table's name says which clock hours of which day it covers. Only those hours are scored:
truth boxes come from the tables, and a detection counts if its middle falls inside a labelled
hour. Matching is ELP's rule, used everywhere else in the paper: a detection and a truth box match
when they overlap by more than 1% of the shorter one in time and in frequency (detections have no
frequency, so they span 5-250 Hz).

Input: one or more results folders made by ElephantRumbleDetector\\rumble_detector.py run
(--model proposed or --model fpi), each holding detector.json and, per recording,
<name>.probs.npy (+ <name>.events.npy for the proposed approach). Detections are made again from
those at every cut-off with the detector's own rule, so no rerun is needed for another cut-off.

  python tools\\score_labelled_hours.py ^
      --app C:\\path\\to\\ElephantRumbleDetector ^
      --truth "L:\\ELP\\Detectors\\Elephant\\Datasets\\Testing\\Truth_Tables\\RumbleOverlap" ^
      --results C:\\dzanga_test\\proposed C:\\dzanga_test\\fpi ^
      --out C:\\dzanga_test\\scores

Writes to --out: report.md (read this), scores.csv (every model x cut-off), per_day.csv and
pr_<model>.csv. Needs only numpy.
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import sys
import time

import numpy as np

OVERLAP = 0.01
DET_FREQ = (5.0, 250.0)
GRID = [round(x, 3) for x in np.arange(0.05, 1.0, 0.05)] + [0.97, 0.98, 0.99, 0.993, 0.995, 0.997, 0.999]
TABLE_RE = re.compile(r"(?:dzan|dz)_(\d{8})_hele_(\d{1,2})-(\d{1,2})", re.I)
FILE_RE = re.compile(r"^([a-z]+\d*[a-z]?)_(\d{8})_(\d{6})$", re.I)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm_name(name):
    """'dzan_20120201_000000.wav' and 'dz_20120201_000000' -> 'dz_20120201_000000'."""
    n = os.path.splitext(os.path.basename(name.strip()))[0].lower()
    return re.sub(r"^dzan_", "dz_", n)


def file_start(name):
    m = FILE_RE.match(norm_name(name))
    if not m:
        return None
    return dt.datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")


def _f(row, *keys):
    for k in keys:
        v = row.get(k)
        if v not in (None, ""):
            try:
                return float(v)
            except ValueError:
                pass
    return None


def read_truth(folder):
    """(boxes, windows). boxes: dicts file, t0, t1 (s in the file), f0, f1, start (datetime), table.
    windows: [(table name, start datetime, end datetime)] from the table names."""
    boxes, windows, skipped = [], [], []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        name = os.path.basename(path)
        m = TABLE_RE.search(name)
        if not m:
            skipped.append(name)
            continue
        day = dt.datetime.strptime(m.group(1), "%Y%m%d")
        h0, h1 = int(m.group(2)), int(m.group(3))
        windows.append((name, day + dt.timedelta(hours=h0), day + dt.timedelta(hours=h1)))
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            for raw in csv.DictReader(f, delimiter="\t"):
                row = {(k or "").strip(): v for k, v in raw.items()}
                fname = row.get("Begin File") or os.path.basename(row.get("Begin Path") or "")
                off = _f(row, "File Offset (s)")
                b, e = _f(row, "Begin Time (s)"), _f(row, "End Time (s)")
                dur = _f(row, "Delta Time (s)")
                if dur is None and b is not None and e is not None:
                    dur = e - b
                if not fname or off is None or dur is None:
                    continue
                start = file_start(fname)
                lo, hi = _f(row, "Low Freq (Hz)"), _f(row, "High Freq (Hz)")
                boxes.append(dict(file=norm_name(fname), t0=off, t1=off + max(dur, 0.0),
                                  f0=lo if lo is not None else 0.0, f1=hi if hi is not None else 1e9,
                                  start=start + dt.timedelta(seconds=off) if start else None, table=name))
    return boxes, windows, skipped


def labelled_spans(windows, fname, seconds):
    """Seconds of one recording inside the labelled windows: [(s0, s1)], merged."""
    start = file_start(fname)
    if start is None:
        return []
    end = start + dt.timedelta(seconds=seconds)
    spans = []
    for _, w0, w1 in windows:
        a, b = max(start, w0), min(end, w1)
        if b > a:
            spans.append(((a - start).total_seconds(), (b - start).total_seconds()))
    spans.sort()
    merged = []
    for s in spans:
        if merged and s[0] <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s[1]))
        else:
            merged.append(s)
    return merged


def inside(t, spans):
    return any(a <= t < b for a, b in spans)


def overlap_ok(a0, a1, b0, b1):
    inter = min(a1, b1) - max(a0, b0)
    shorter = min(a1 - a0, b1 - b0)
    if shorter <= 0:
        return inter >= 0 and max(a0, b0) <= min(a1, b1)
    return inter > OVERLAP * shorter


def match(dets, truth):
    """dets: (n, 2) seconds; truth: list of boxes of the same file. -> (det hit mask, truth hit mask)."""
    dh = np.zeros(len(dets), bool)
    th = np.zeros(len(truth), bool)
    if not len(dets) or not truth:
        return dh, th
    order = np.argsort(dets[:, 0])
    ds = dets[order]
    starts = ds[:, 0]
    width = float(np.max(ds[:, 1] - ds[:, 0])) if len(ds) else 0.0
    for j, t in enumerate(truth):
        if not overlap_ok(t["f0"], t["f1"], *DET_FREQ):
            continue
        lo = np.searchsorted(starts, t["t0"] - width, "left")
        hi = np.searchsorted(starts, t["t1"], "right")
        for i in range(lo, hi):
            if overlap_ok(ds[i, 0], ds[i, 1], t["t0"], t["t1"]):
                dh[order[i]] = True
                th[j] = True
    return dh, th


class Results:
    """One results folder of rumble_detector.py: its detector's rule and saved arrays."""

    def __init__(self, folder, rd):
        self.folder, self.rd = folder, rd
        info = json.load(open(os.path.join(folder, "detector.json")))
        self.info = info
        self.rule, self.cut_off = info["rule"], float(info["cut_off"])
        self.key = info.get("model_key") or ("proposed" if "proposed" in info.get("model", "") else "fpi")
        self.label = info.get("model_label") or info.get("detector") or os.path.basename(folder)
        self.files = {}
        for p in glob.glob(os.path.join(folder, "**", "*" + rd.PROBS_SUFFIX), recursive=True):
            base = p[: -len(rd.PROBS_SUFFIX)]
            self.files[norm_name(base)] = base

    def all_alarms(self, base):
        """(n, 3) array: start s, end s, score of every alarm the detector can make (any cut-off)."""
        rd = self.rd
        prob = np.load(base + rd.PROBS_SUFFIX, mmap_mode="r")
        seconds = len(prob) * rd.FRAME_SECONDS
        ev_path = base + getattr(rd, "EVENTS_SUFFIX", ".events.npy")
        if os.path.exists(ev_path):
            ev = np.load(ev_path)
            a = np.column_stack([ev[:, 0] * rd.FRAME_SECONDS, (ev[:, 1] + 1) * rd.FRAME_SECONDS, ev[:, 3]]) \
                if len(ev) else np.zeros((0, 3))
        else:
            st, en, sc = rd.alarms(np.asarray(prob, dtype=np.float32), self.rule)
            a = np.column_stack([st * rd.FRAME_SECONDS, (en + 1) * rd.FRAME_SECONDS, sc]) if len(st) \
                else np.zeros((0, 3))
        return a.astype(np.float64), seconds


def score_model(res, truth_by_file, windows, cutoffs):
    """Rows per cut-off over all labelled hours, and per-day rows at the standard cut-off."""
    per_file = []
    missing = []
    for fname, tboxes in sorted(truth_by_file.items()):
        if fname not in res.files:
            missing.append(fname)
            continue
        alarms, seconds = res.all_alarms(res.files[fname])
        spans = labelled_spans(windows, fname, seconds)
        mids = (alarms[:, 0] + alarms[:, 1]) / 2 if len(alarms) else np.zeros(0)
        keep = np.array([inside(m, spans) for m in mids], bool) if len(mids) else np.zeros(0, bool)
        alarms = alarms[keep] if len(alarms) else alarms
        tb = [t for t in tboxes if inside((t["t0"] + t["t1"]) / 2, spans)]
        hours = sum(b - a for a, b in spans) / 3600
        per_file.append((fname, alarms, tb, hours, len(tboxes) - len(tb)))
    rows = []
    for c in cutoffs:
        nd = tp_d = nt = tp_t = 0
        hours = 0.0
        for fname, alarms, tb, h, _ in per_file:
            d = alarms[alarms[:, 2] >= c][:, :2] if len(alarms) else np.zeros((0, 2))
            dh, th = match(d, tb)
            nd += len(d)
            tp_d += int(dh.sum())
            nt += len(tb)
            tp_t += int(th.sum())
            hours += h
        rows.append(dict(model=res.key, cut_off=c, detections=nd, true_detections=tp_d, rumbles=nt,
                         rumbles_found=tp_t, hours=round(hours, 3),
                         recall=tp_t / nt if nt else float("nan"),
                         precision=tp_d / nd if nd else float("nan"),
                         fa_per_hour=(nd - tp_d) / hours if hours else float("nan")))
    days = []
    for c in sorted({res.cut_off, 0.5}):
        by_day = {}
        for fname, alarms, tb, h, _ in per_file:
            day = fname.split("_")[1]
            d = alarms[alarms[:, 2] >= c][:, :2] if len(alarms) else np.zeros((0, 2))
            dh, th = match(d, tb)
            s = by_day.setdefault(day, dict(model=res.key, cut_off=c, day=day, hours=0.0, rumbles=0,
                                            rumbles_found=0, detections=0, true_detections=0))
            s["hours"] += h
            s["rumbles"] += len(tb)
            s["rumbles_found"] += int(th.sum())
            s["detections"] += len(d)
            s["true_detections"] += int(dh.sum())
        for s in by_day.values():
            s["recall"] = s["rumbles_found"] / s["rumbles"] if s["rumbles"] else float("nan")
            s["precision"] = s["true_detections"] / s["detections"] if s["detections"] else float("nan")
            s["fa_per_hour"] = (s["detections"] - s["true_detections"]) / s["hours"] if s["hours"] else float("nan")
            s["hours"] = round(s["hours"], 3)
            days.append(s)
    outside = sum(x[4] for x in per_file)
    return rows, days, missing, outside, per_file


RAVEN = ["Selection", "View", "Channel", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)",
         "Begin Path", "File Offset (s)", "Begin File", "Score", "Result"]
AUDIO_EXT = (".wav", ".flac", ".aif", ".aiff")


def find_audio_paths(folders):
    """recording name -> full path of its sound file, from the given folders (searched recursively)."""
    found = {}
    for folder in folders:
        if not folder:
            continue
        if os.path.isfile(folder):
            found.setdefault(norm_name(folder), os.path.abspath(folder))
            continue
        for p in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
            if p.lower().endswith(AUDIO_EXT):
                found.setdefault(norm_name(p), os.path.abspath(p))
    return found


def audio_seconds(path, fallback):
    """Exact length of a sound file (so Raven's running time lines up); the probs length if unreadable."""
    try:
        import soundfile
        return soundfile.info(path).duration
    except Exception:
        pass
    try:
        import wave
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return fallback


def write_review_tables(res, per_file, cutoffs, folder, audio):
    """Per cut-off, two Raven tables covering every recording: <key>_<c>_detections.txt (every detection
    in the labelled hours; Result = rumble / false alarm), <key>_<c>_false_alarms.txt (only those) and
    <key>_<c>_missed_rumbles.txt. Begin Path
    holds each recording's full path and Begin Time runs on across the recordings in name order, as in
    a Raven multi-file table, so dropping the table into Raven opens the recordings with it."""
    os.makedirs(folder, exist_ok=True)
    files = sorted(per_file, key=lambda x: x[0])
    offsets, t = {}, 0.0
    for fname, *_ in files:
        offsets[fname] = t
        prob = np.load(res.files[fname] + res.rd.PROBS_SUFFIX, mmap_mode="r")
        t += audio_seconds(audio.get(fname, ""), len(prob) * res.rd.FRAME_SECONDS)
    written = []
    for c in cutoffs:
        det_rows, miss_rows = [], []
        for fname, alarms, tb, _, _ in files:
            d = alarms[alarms[:, 2] >= c] if len(alarms) else np.zeros((0, 3))
            d = d[np.argsort(d[:, 0])] if len(d) else d
            dh, th = match(d[:, :2], tb)
            path, base, off = audio.get(fname, fname + ".wav"), os.path.basename(audio.get(fname, fname + ".wav")), offsets[fname]
            for row, hit in zip(d, dh):
                det_rows.append([off + row[0], off + row[1], DET_FREQ[0], DET_FREQ[1], path, row[0], base,
                                 f"{row[2]:.4f}", "rumble" if hit else "false alarm"])
            miss = sorted((tt for tt, h in zip(tb, th) if not h), key=lambda x: x["t0"])
            for tt in miss:
                miss_rows.append([off + tt["t0"], off + tt["t1"], tt["f0"], tt["f1"], path, tt["t0"], base, "",
                                  "missed"])
            written.append((res.key, c, fname, len(d), int(dh.sum()), len(miss)))
        fa_rows = [r for r in det_rows if r[8] == "false alarm"]
        for suffix, rows in (("detections", det_rows), ("false_alarms", fa_rows), ("missed_rumbles", miss_rows)):
            with open(os.path.join(folder, f"{res.key}_{c:g}_{suffix}.txt"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(RAVEN)
                for i, r in enumerate(rows, 1):
                    w.writerow([i, "Spectrogram 1", 1, f"{r[0]:.3f}", f"{r[1]:.3f}", f"{r[2]:.1f}", f"{r[3]:.1f}",
                                r[4], f"{r[5]:.3f}", r[6], r[7], r[8]])
    return written


def fmt(r):
    def g(x, p):
        return "-" if x != x else f"{x:.{p}f}"
    return f"{g(r['recall'], 3)} / {g(r['precision'], 3)} / {g(r['fa_per_hour'], 2)}"


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", required=True, help="the ElephantRumbleDetector folder (its rumble_detector.py)")
    ap.add_argument("--truth", required=True, help="folder of the labelled-hour Raven tables")
    ap.add_argument("--results", nargs="+", required=True, help="results folders of rumble_detector.py run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", type=float, nargs="*", default=None,
                    help="cut-offs to write Raven review tables at (default: each detector's standard cut-off, 0.5, and 0.87 for the proposed approach;"
                         " --tables with no value writes none)")
    ap.add_argument("--audio", nargs="*", default=None,
                    help="folder(s) holding the recordings, for the Begin Path column of the Raven tables"
                         " (default: the folders the detector was run on, from detector.json)")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.abspath(a.app))
    import rumble_detector as rd  # noqa: E402  the detector's own alarm rule and file names

    os.makedirs(a.out, exist_ok=True)
    boxes, windows, skipped = read_truth(a.truth)
    if not boxes:
        sys.exit(f"no truth boxes read from {a.truth}")
    truth_by_file = {}
    for b in boxes:
        truth_by_file.setdefault(b["file"], []).append(b)
    log(f"{len(boxes)} truth boxes in {len(windows)} tables, {len(truth_by_file)} recordings")

    all_rows, all_days, summary, tables_written = [], [], [], []
    for folder in a.results:
        res = Results(folder, rd)
        cutoffs = sorted(set(GRID + [res.cut_off, 0.5, 0.8, 0.87]))
        rows, days, missing, outside, per_file = score_model(res, truth_by_file, windows, cutoffs)
        tcuts = sorted({res.cut_off, 0.5} | ({0.87} if res.key == "proposed" else set())) if a.tables is None else a.tables
        audio = find_audio_paths(a.audio if a.audio is not None else res.info.get("inputs", [])) if tcuts else {}
        if tcuts and not audio:
            log(f"{res.label}: recordings not found, so Begin Path holds only file names (use --audio)")
        for key, c, fname, nd, ntp, nmiss in write_review_tables(res, per_file, tcuts, os.path.join(a.out, "raven"),
                                                                 audio):
            tables_written.append((key, c, fname, nd, ntp, nmiss))
        all_rows += rows
        all_days += days
        write_csv(os.path.join(a.out, f"pr_{res.key}.csv"), rows)
        std = min(rows, key=lambda r: abs(r["cut_off"] - res.cut_off))
        half = min(rows, key=lambda r: abs(r["cut_off"] - 0.5))
        reach = max((r["recall"] for r in rows if r["recall"] == r["recall"]), default=float("nan"))
        summary.append((res, std, half, reach, missing, outside))
        log(f"{res.label}: standard {res.cut_off} -> {fmt(std)}; 0.5 -> {fmt(half)}")
    write_csv(os.path.join(a.out, "scores.csv"), all_rows)
    write_csv(os.path.join(a.out, "per_day.csv"), all_days)

    hours = summary[0][1]["hours"] if summary else 0
    md = ["# Rumble Detector on the labelled Dzanga hours", "",
          f"Written {time.strftime('%Y-%m-%d %H:%M')} by tools/score_labelled_hours.py. "
          f"{len(boxes):,} hand-labelled rumbles in {len(windows)} tables, {hours:.1f} labelled hours "
          f"over {len(truth_by_file)} recordings. Matching: more than 1% overlap of the shorter box in time "
          "and frequency (detections span 5-250 Hz). A detection counts if its middle is in a labelled hour.",
          "", "Each cell: recall / precision / false alarms per hour.", "",
          "| Detector | Standard cut-off | At the standard cut-off | At 0.5 | Highest recall at any cut-off |",
          "|---|---|---|---|---|"]
    for res, std, half, reach, _, _ in summary:
        md.append(f"| {res.label} | {res.cut_off} | {fmt(std)} | {fmt(half)} | {reach:.3f} |")
    md += ["", "## Per day", "", "| Detector | Cut-off | Day | Hours | Rumbles | Recall | Precision | FA per hour |",
           "|---|---|---|---|---|---|---|---|"]
    for d in all_days:
        md.append(f"| {d['model']} | {d['cut_off']} | {d['day']} | {d['hours']:.1f} | {d['rumbles']} | "
                  f"{d['recall']:.3f} | {d['precision']:.3f} | {d['fa_per_hour']:.2f} |")
    md += ["", "## Notes", ""]
    for res, _, _, _, missing, outside in summary:
        if missing:
            md.append(f"- {res.label}: no results for {', '.join(missing)} (those recordings are left out for it).")
        if outside:
            md.append(f"- {res.label}: {outside} truth boxes have their middle outside their table's hours "
                      "and are not scored.")
    if skipped:
        md.append(f"- Tables whose names give no hours, not used: {', '.join(skipped)}.")
    md.append("- Full precision-recall data: pr_<model>.csv; every model and cut-off: scores.csv.")
    if tables_written:
        md += ["", "## Raven review tables", "",
               "In raven\\: two tables per detector and cut-off, each covering all the recordings: "
               "<detector>_<cut-off>_detections.txt (every detection in the labelled hours; the Result column says "
               "rumble or false alarm), <detector>_<cut-off>_false_alarms.txt (only the false alarms) and "
               "<detector>_<cut-off>_missed_rumbles.txt (labelled rumbles it did not "
               "find). Begin Path holds each recording's full path and Begin Time runs on across the recordings, "
               "so dragging a table into Raven (or File > Open Selection Table) opens the recordings with it. "
               "Detections cover the labelled hours only. Counts per recording:", "",
               "| Detector | Cut-off | Recording | Detections | On a rumble | False alarms | Rumbles missed |",
               "|---|---|---|---|---|---|---|"]
        for key, c, fname, nd, ntp, nmiss in tables_written:
            md.append(f"| {key} | {c:g} | {fname} | {nd} | {ntp} | {nd - ntp} | {nmiss} |")
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    log(f"wrote {os.path.join(a.out, 'report.md')}")


if __name__ == "__main__":
    main()
