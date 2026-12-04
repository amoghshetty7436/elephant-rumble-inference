"""Tests of tools/paper_extras.py and tools/rebuild.py: the counting helpers on hand-made
numbers, and both scripts end to end on the tiny fake Datasets tree after a short round 2."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("scipy")
import candidates as cd  # noqa: E402
import dataset_configs as dc  # noqa: E402
import paper_extras as pe  # noqa: E402
import rebuild as rb  # noqa: E402
import round2 as r2  # noqa: E402
import study as st  # noqa: E402
from tests.test_dataset_configs import source, snapshot  # noqa: E402,F401


def row(v, hit, best, hours=1.0, key="nn01a_20200101_000000"):
    return dict(day=("p", key), hours=hours, v=np.asarray(v, float), hit=np.asarray(hit, bool),
                best=np.asarray(best, float), length=np.ones(len(best)), start=np.zeros(len(best)))


def test_counts_and_metrics():
    rows = [row([0.9, 0.5, 0.95], [True, False, False], [0.9, -np.inf], hours=2.0),
            row([0.99], [True], [0.99, 0.3], hours=1.0)]
    c = pe.counts(rows, 0.8)
    assert c.tolist() == [[2, 1, 1, 2, 2], [1, 1, 1, 2, 1]]
    m = pe.metrics(c.sum(0))
    assert m["recall"] == pytest.approx(0.5) and m["precision"] == pytest.approx(2 / 3)
    assert m["fp_per_hour"] == pytest.approx(1 / 3)


def test_bootstrap_of_identical_days_has_no_spread():
    rows = [row([0.9, 0.2], [True, False], [0.9]) for _ in range(6)]
    c = pe.counts(rows, 0.5)
    bm = pe.boot_metrics(c, pe.clusters(rows, "day"), pe.boot_index(6, 0, 200))
    assert pe.ci(bm["recall"]) == (1.0, 1.0) and pe.ci(bm["fp_per_hour"]) == (0.0, 0.0)


def test_site_clusters_group_recordings_of_one_site():
    rows = [row([], [], [], key=k) for k in ("nn01a_20200101_0", "nn01a_20200102_0", "nn02b_20200101_0")]
    assert sorted(map(sorted, pe.clusters(rows, "site"))) == [[0, 1], [2]]


def test_event_ap():
    # perfect ranking: every detection above every false alarm, all rumbles reachable
    perfect = [row([0.9, 0.8, 0.1], [True, True, False], [0.9, 0.8])]
    assert pe.event_ap(perfect) == pytest.approx(1.0)
    # a rumble no alarm reaches caps the curve at recall 0.5
    capped = [row([0.9], [True], [0.9, -np.inf])]
    assert pe.event_ap(capped) == pytest.approx(0.5)


def test_padded_truth_counts_near_misses():
    class T:
        days, n, hours = {}, 0, 0.0

        def match(self, day, s, e, v):
            return (s <= 10) & (e >= 10), np.array([v.max() if len(v) else -np.inf])
    t = pe.PaddedTruth(T(), 2 * dc.FRAME_SECONDS)
    hit, _ = t.match("d", np.array([12]), np.array([14]), np.array([0.9]))
    assert hit.tolist() == [True]


def test_fusions_keep_the_final_model_as_the_geometric_mean():
    fn = dict(pe.FUSIONS)["geometric mean (final model)"]
    assert fn(np.array([0.81]), np.array([0.25]))[0] == pytest.approx(0.45)
    assert dict(pe.FUSIONS)["minimum"](np.array([0.3]), np.array([0.7]))[0] == pytest.approx(0.3)


def test_paper_extras_and_rebuild_end_to_end(source, monkeypatch):  # noqa: F811
    monkeypatch.setattr(dc, "HELDOUT_FOREST_DAYS", 2)
    dc.main(["--source", str(source), "--minutes", "0.01", "--fake-embedder", "--configs", "A", "B", "C", "D"])
    dc.main(["--source", str(source), "--minutes", "0.01", "--fake-embedder", "--configs", "E", "--best", "A"])
    for k, v in dict(CHECK_EVERY=150, PATIENCE=2, MAX_CHECKS=4, HELDOUT_ONE_IN=3).items():
        monkeypatch.setattr(st, k, v)
    small = dict(on=[0.5, 0.3], min_frames=[2, 4], smooth=[1], gap=[0], score=["mean", "max"])
    monkeypatch.setattr(st, "ROUND1_RULES", small)
    monkeypatch.setattr(st.im, "RULE_OPTIONS", small)
    st.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--finish-by", "none",
             "--round1", "E2", "--start-from", "E2", "--no-augmentation"])
    for k, v in dict(VER_MAX_EPOCHS=2, VER_PATIENCE=1, VER_NEG_PER_DAY=10, VER_POS_PER_DAY=10).items():
        monkeypatch.setattr(cd, k, v)
    monkeypatch.setattr(r2, "NEG_PER_STAGE", 10)
    monkeypatch.setattr(r2, "CHECKED_STAGES", len(r2.STAGES))   # so late_ens is always checked
    cd.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--only", "m4", "m6"])
    r2.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--archs", "efficientnet_b0",
             "--skip", "dasheng06b", "dasheng_ft"])
    out = source / "Configurations"
    assert (out / "_round2" / "checked" / f"{pe.FINAL}.json").exists()

    before = snapshot(source)
    pe.main(["all", "--source", str(source), "--seeds", "2", "--fake-embedder", "--subsets", "2", "--boot", "50"])
    paper = out / "_paper"
    assert not (out / "_round2" / "failed.txt").exists() or "paper_extras" not in (out / "_round2" / "failed.txt").read_text()
    md = (paper / "paper_extras.md").read_text()
    for title in ("confidence intervals", "Ensemble size", "combined", "matching rule", "Breakdown"):
        assert title in md, title
    raw = paper / "raw" / pe.safe_name(pe.FINAL)
    for split, _ in pe.SPLITS:
        for kind in ("detections", "rumbles", "per_recording", "pr_curve"):
            assert (raw / f"{split}_{kind}.csv").exists(), (split, kind)
    det = (raw / "sampleA_detections.csv").read_text().splitlines()
    assert det[0].startswith("pool,recording,start_s") and len(det) > 1
    ci = json.load(open(paper / "ci.json"))
    fin = ci["sets"]["sampleA"][pe.FINAL]["80"]
    assert fin["recall_ci"][0] <= fin["recall"] <= fin["recall_ci"][1]
    assert "vs_final" in ci["sets"]["sampleA"]["aves#0"]
    # the point estimates agree with round 2's own test scoring
    r2fin = json.load(open(out / "_round2" / "final.json"))[pe.FINAL]["sets"]["sampleA"]["80"]["mean"]
    assert fin["recall"] == pytest.approx(r2fin["recall"], abs=1e-9)
    assert fin["fp_per_hour"] == pytest.approx(r2fin["fp_per_hour"], abs=1e-9)
    ens = (paper / "ensemble_size.csv").read_text().splitlines()
    assert len(ens) == 1 + 4 * 2
    assert len((paper / "fusion.csv").read_text().splitlines()) == 1 + len(pe.FUSIONS)
    # geometric mean on validation = round 2's final model
    fus = json.load(open(paper / "fusion.json"))
    geo = next(f for f in fus if f["combination"].startswith("geometric"))
    r2v = json.load(open(out / "_round2" / "checked" / f"{pe.FINAL}.json"))
    if r2v["combine"] == "geomean" and r2v["summary"]["score"]:
        assert geo["summary"]["score"][0] == pytest.approx(r2v["summary"]["score"][0])
    # only _paper (and round 2's cut store) were written
    after = snapshot(source)
    mine = (str(paper), str(out / "_round2" / "cuts"), str(out / "_round2" / "failed.txt"))
    assert not [p for p, m in before.items() if after.get(p) != m and not p.startswith(mine)]
    assert not [p for p in after if p not in before and not p.startswith(mine)]

    # the published detectors' scorer, with fake tool outputs and the proposed model's raw files
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "baselines"))
    import compare  # noqa: E402
    bl = source.parent / "baselines"
    compare.main(["list", "--source", str(source), "--out", str(bl)])
    listed = compare.read_list(str(bl))
    assert listed
    rng = np.random.default_rng(0)
    for det in ("etm", "dfs"):
        for p, k, h in listed:
            (bl / det / p).mkdir(parents=True, exist_ok=True)
            starts = np.sort(rng.uniform(0, h * 3600 - 10, 20))
            rows = ["t_start,t_end,f_low,f_high,score"] + \
                [f"{t:.2f},{t + 6:.2f},10,60,{rng.uniform():.3f}" for t in starts]
            (bl / det / p / f"{k}.csv").write_text("\n".join(rows) + "\n")
    compare.main(["score", "--source", str(source), "--out", str(bl), "--proposed", str(raw)])
    res = json.load(open(bl / "baselines.json"))
    assert set(res) == {"etm", "dfs", "proposed"}
    # the proposed model scored by compare.py = its own scoring in paper_extras (same days, rule, cut-off)
    cut = res["proposed"]["cutoffs"]["at_80"]
    got = res["proposed"]["sets"]["sampleA"]["at_80"]
    assert got["recall"] >= 0 and "Proposed approach" in (bl / "baselines.md").read_text()
    own = json.load(open(paper / "ci.json"))["sets"]["sampleA"][pe.FINAL]["80"]
    if cut is not None and abs(cut - own["cut"]) < 1e-9:
        assert got["recall"] == pytest.approx(own["recall"], abs=1e-9)
        assert got["precision"] == pytest.approx(own["precision"], abs=1e-9)

    # leaving a test recording out (faulty labels) redoes every saved test score without it
    gone = sorted(json.load(open(paper / "ci.json"))["sets"]["sampleA"][pe.FINAL]["80"].get("files", [])) or None
    lab_keys = [k for p, k, _ in compare.read_list(str(bl)) if p == "sampleB" and k not in dc.EXCLUDED_TEST_FILES]
    drop = lab_keys[0]
    before_list = dict(dc.EXCLUDED_TEST_FILES)
    monkeypatch.setattr(dc, "EXCLUDED_TEST_FILES", {**before_list, drop: "test: labels do not match"})
    r2.main(["final", "--source", str(source), "--seeds", "2", "--fake-embedder", "--archs", "efficientnet_b0",
             "--skip", "dasheng06b", "dasheng_ft"])
    fin2 = json.load(open(out / "_round2" / "final.json"))
    assert all(v["excluded_tests"] == sorted([drop, *before_list]) for v in fin2.values())
    pe.main(["dump", "--source", str(source), "--seeds", "2", "--fake-embedder"])
    rec = (raw / "sampleB_per_recording.csv").read_text()
    assert drop not in rec and lab_keys[1] in rec
    pe.main(["all", "--source", str(source), "--seeds", "2", "--fake-embedder", "--subsets", "2", "--boot", "50"])
    assert "left out" in (paper / "paper_extras.md").read_text()
    assert gone is None or drop not in gone
    monkeypatch.setattr(dc, "EXCLUDED_TEST_FILES", before_list)

    # a rebuild with other seeds, then the summary over builds
    rb.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--seed", "10"])
    rr = out / "_rebuild_seed10"
    assert not (rr / "failed.txt").exists(), (rr / "failed.txt").read_text()
    for s in rb.STAGES:
        assert json.load(open(rr / s / "results.json"))["seeds"] == [10, 11]
    assert (rr / "checked" / f"{rb.FINAL}.json").exists()
    assert (rr / "folds" / "aves_fold0.pth").exists() and (rr / "folds" / "dasheng_fold1.pth").exists()
    assert rb.FINAL in json.load(open(rr / "final.json"))
    # its heads are new: different weights from round 1's Dasheng heads
    new = torch.load(rr / "dasheng" / "model_seed10.pth")
    old = torch.load(out / "_candidates" / "m6_dasheng" / "model_seed0.pth")
    assert any(not torch.equal(new[k], old[k]) for k in new)
    rb.main(["summary", "--source", str(source), "--seeds", "2"])
    summ = (paper / "rebuilds.md").read_text()
    assert "rebuild (seeds 10-11)" in summ and f"| {rb.FINAL} | 2 |" in summ
    with pytest.raises(SystemExit):
        rb.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--seed", "1"])
