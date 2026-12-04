"""Tests of tools/checker_window.py and tools/data_studies.py end to end on the tiny fake
Datasets tree after a short round 2."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("scipy")
import candidates as cd  # noqa: E402
import checker_window as cw  # noqa: E402
import data_studies as ds  # noqa: E402
import dataset_configs as dc  # noqa: E402
import round2 as r2  # noqa: E402
import study as st  # noqa: E402
from tests.test_dataset_configs import source, snapshot  # noqa: E402,F401


def test_site_groups_balance_days_and_cover_every_site():
    days = [("p", f"nn0{i}a_2020010{j}_0") for i, n in ((1, 5), (2, 3), (3, 2), (4, 2)) for j in range(n)]
    g = ds.site_groups(days, 3)
    assert sorted(s for x in g for s in x) == ["nn01a", "nn02a", "nn03a", "nn04a"]
    assert ["nn01a"] in g


def test_size_subsets_are_nested_and_keep_noise():
    keys = [f"nn01a_202001{i:02d}_0" for i in range(1, 31)]
    q = [k for k in keys if ds.keep(("size", 0.25), "p", k)]
    h = [k for k in keys if ds.keep(("size", 0.5), "p", k)]
    assert set(q) <= set(h) and len(q) < len(h) < len(keys)
    assert ds.keep(("size", 0.0), "noise", "x") and ds.keep(("sites", ["nn01a"]), "noise", "nn01a_x")
    assert not ds.keep(("sites", ["nn01a"]), "p", "nn01a_20200101_0")


def test_studies_end_to_end(source, monkeypatch):  # noqa: F811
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
    monkeypatch.setattr(r2, "CHECKED_STAGES", len(r2.STAGES))
    cd.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--only", "m4", "m6"])
    r2.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--archs", "efficientnet_b0",
             "--skip", "dasheng06b", "dasheng_ft"])
    out = source / "Configurations"
    before = snapshot(source)

    # checker window: 16 s, trained and scored; round 2 untouched
    cw.main(["--source", str(source), "--seeds", "2", "--fake-embedder", "--lengths", "16"])
    me = out / "_checker_window" / "16s"
    assert not (me / "failed.txt").exists(), (me / "failed.txt").read_text()
    with __import__("numpy").load(next((me / "cuts" / "validation").rglob("*.npz"))) as z:
        assert z["x"].shape[2] == cd.cut_cols() - (40 - 24) * 500 // cd.VER_HOP
    assert cd.VER_USE_S == 32.0 and cd.VER_CUT_S == 40.0
    v = json.load(open(me / "checked" / f"{cw.FINAL}.json"))
    assert v["seeds"] == [0, 1]
    assert cw.FINAL in json.load(open(me / "final.json"))
    md = (out / "_paper" / "checker_window.md").read_text()
    assert "| 16 s |" in md and "| 32 s (final) |" in md

    # training-data studies
    ds.main(["--source", str(source), "--seeds", "2", "--fake-embedder"])
    base = out / "_data_study"
    for n in ("full", "size25", "size50"):
        assert (base / n / "results.json").exists(), n
        assert not (base / n / "failed.txt").exists(), (base / n / "failed.txt").read_text()
    sites = sorted(p.name for p in base.iterdir() if p.name.startswith("sites"))
    assert sites
    r = json.load(open(base / sites[0] / "results.json"))
    assert r["condition"]["kind"] == "sites" and r["sets"]["validation"]["days"] > 0
    full = json.load(open(base / "full" / "results.json"))
    assert full["cuts"]["80"] is not None
    md = (out / "_paper" / "data_study.md").read_text()
    assert "How much labelled data" in md and "never heard" in md

    after = snapshot(source)
    mine = tuple(str(out / d) for d in ("_checker_window", "_data_study", "_paper"))
    assert not [p for p, m in before.items() if after.get(p) != m and not p.startswith(mine)]
    assert not [p for p in after if p not in before and not p.startswith(mine)]
