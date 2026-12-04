import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import score_labelled_hours as sl  # noqa: E402

APP = os.path.join(HERE, "..", "ElephantRumbleDetector")
HEAD = ("Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\tHigh Freq (Hz)\t"
        "Begin Date\tBegin Hour\tBegin Path\tBegin File\tFile Offset (s)\n")
FS = 0.64


def make(tmp):
    truth = tmp / "truth"
    truth.mkdir()
    (truth / "dzan_20120201_hele_00-01hr_ok.txt").write_text(
        HEAD + "1\tS\t1\t100\t110\t10\t40\t\t\tx\tdzan_20120201_000000.wav\t100\n"
               "2\tS\t1\t500\t505\t10\t40\t\t\tx\tdzan_20120201_000000.wav\t500\n")
    # second file of the day starts 13:46:48; 15:00 is 4392 s into it
    (truth / "dzan_20120222_hele_14-16hr_ok.txt").write_text(
        HEAD + "1\tS\t1\t0\t8\t10\t40\t\t\tx\tdzan_20120222_134648.wav\t4392\n")
    res = tmp / "fpi"
    (res / "4kHz").mkdir(parents=True)
    n = int(3 * 3600 / FS)
    p = np.zeros(n, np.float32)
    p[int(100 / FS):int(110 / FS)] = 0.999   # finds rumble 1
    p[int(2000 / FS):int(2010 / FS)] = 0.999  # false alarm inside the labelled hour
    p[int(5000 / FS):int(5010 / FS)] = 0.999  # outside the labelled hour: not scored
    np.save(res / "4kHz" / "dz_20120201_000000.probs.npy", p)
    q = np.zeros(n, np.float32)
    q[int(4392 / FS):int(4400 / FS)] = 0.6
    np.save(res / "4kHz" / "dz_20120222_134648.probs.npy", q)
    (res / "detector.json").write_text(json.dumps(
        {"rule": {"on": 0.2, "min_frames": 3, "smooth": 5, "gap": 3, "score": "max"},
         "cut_off": 0.993, "model_key": "fpi", "model_label": "FPI"}))
    return truth, res


def test_labelled_hours_only(tmp_path):
    truth, res = make(tmp_path)
    out = tmp_path / "out"
    sl.main(["--app", APP, "--truth", str(truth), "--results", str(res), "--out", str(out)])
    rows = {round(float(r.split(",")[1]), 3): r.split(",") for r in open(out / "scores.csv").read().splitlines()[1:]}
    # columns: model, cut_off, detections, true_detections, rumbles, rumbles_found, hours, ...
    at5 = rows[0.5]
    assert at5[2:7] == ["3", "2", "3", "2", "3.0"]       # 3 alarms in labelled hours (2 real), 3 labelled hours
    at993 = rows[0.993]
    assert at993[2:6] == ["2", "1", "3", "1"]            # the 0.6 alarm drops out
    assert "labelled Dzanga hours" in open(out / "report.md").read()


def test_spans_cross_file_boundary():
    windows = [("t", sl.file_start("dz_20120222_000000"), sl.file_start("dz_20120222_000000")
                + __import__("datetime").timedelta(hours=14))]
    # the second file starts 13:46:48, so only its first 792 s are inside 00-14 h
    assert sl.labelled_spans(windows, "dz_20120222_134648", 10 * 3600) == [(0.0, 792.0)]


def test_review_tables(tmp_path):
    import wave
    truth, res = make(tmp_path)
    audio = tmp_path / "audio"
    audio.mkdir()
    for name, secs in (("dz_20120201_000000", 1000), ("dz_20120222_134648", 50)):
        with wave.open(str(audio / (name + ".wav")), "wb") as w:   # 1000 s at 10 Hz: tiny files, real lengths
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(10); w.writeframes(b"\0\0" * 10 * secs)
    out = tmp_path / "out"
    sl.main(["--app", APP, "--truth", str(truth), "--results", str(res), "--out", str(out), "--tables", "0.5",
             "--audio", str(audio)])
    det = [r.split("\t") for r in (out / "raven" / "fpi_0.5_detections.txt").read_text().splitlines()]
    assert det[0] == sl.RAVEN
    assert [r[-1] for r in det[1:]] == ["rumble", "false alarm", "rumble"]   # both recordings in one table
    assert det[1][7] == str(audio / "dz_20120201_000000.wav")
    last = det[3]
    assert last[9] == "dz_20120222_134648.wav"
    # second recording: Begin Time = 1000 s (length of the first file) + its offset in its own file
    assert abs(float(last[3]) - (1000 + float(last[8]))) < 1e-6
    fa = (out / "raven" / "fpi_0.5_false_alarms.txt").read_text().splitlines()
    assert len(fa) == 2 and fa[1].split("\t")[-1] == "false alarm" and fa[1].split("\t")[0] == "1"
    miss = (out / "raven" / "fpi_0.5_missed_rumbles.txt").read_text().splitlines()
    assert len(miss) == 2 and miss[1].split("\t")[3] == "500.000"
