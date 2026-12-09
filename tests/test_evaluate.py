import json

import numpy as np
import pytest

from solar_hc.learning import evaluate as ev


def make_index():
    # Two feeders: A (2 samples, test) and B (1 sample, test), plus C in train.
    samples = ["A/base_timeseries/s1", "A/base_timeseries/s2", "B/base_timeseries/s1", "C/base_timeseries/s1"]
    feeders = ["A", "B", "C"]
    split_of = {"A": "test", "B": "test", "C": "train"}
    meta = []
    for sid in samples:
        f = sid.split("/")[0]
        meta.append({"feeder_id": f, "split": split_of[f], "region": "SFO" if f != "B" else "GSO",
                     "environment": "urban", "scenario": "base_timeseries", "season": 1, "hour": 9.0,
                     "node_count": 30, "feeder_size_bin": "20-99"})
    s = np.array([0, 0, 1, 2, 2, 3])
    node = np.array([1, 2, 1, 0, 5, 3])
    y = np.array([10.0, 20.0, 30.0, 40.0, 100.0, 7.0])
    depth = np.array([1, 2, 1, 0, 7, 3])
    feeder = np.array([0, 0, 0, 1, 1, 2])
    split = np.array([meta[i]["split"] for i in s])
    return ev.Index(samples, meta, feeders, s, node, y, depth, feeder, split, "test", None)


def preds(index, values):
    return [index.samples[i] for i in index.s], index.node.copy(), np.asarray(values, float), index.y.copy()


def test_point_metrics_pool_nodes():
    index = make_index()
    p = index.y.copy()
    p[:5] += np.array([1.0, -2.0, 3.0, 0.0, 50.0])
    report = ev.score(index, preds(index, p), "test", n_boot=200, breakdowns=False)
    m = report["metrics"]
    assert report["labeled_nodes"] == 5 and report["feeders"] == 2
    assert m["mae_kw"]["value"] == pytest.approx(56 / 5)
    assert m["rmse_kw"]["value"] == pytest.approx(np.sqrt((1 + 4 + 9 + 0 + 2500) / 5))
    assert m["bias_kw"]["value"] == pytest.approx(52 / 5)
    # within 20%: errors 1/10, 2/20, 3/30, 0/40 are within; 50/100 is not.
    assert m["within_20pct"]["value"] == pytest.approx(4 / 5)
    lo, hi = m["mae_kw"]["ci95"]
    assert lo <= m["mae_kw"]["value"] <= hi


def test_false_and_missed_approvals():
    index = make_index()
    p = np.array([25.0, 19.0, 30.0, 40.0, 100.0, 7.0])  # node0 falsely approved at 20 kW, node1 missed
    m = ev.score(index, preds(index, p), "test", requests=(20.0,), n_boot=50, breakdowns=False)["metrics"]
    assert m["false_approval_20kw"]["value"] == pytest.approx(1 / 4)  # approvals: 25,30,40,100
    assert m["missed_approval_20kw"]["value"] == pytest.approx(1 / 4)  # feasible: 20,30,40,100


def test_perfect_predictions_have_zero_error_and_bootstrap_is_deterministic():
    index = make_index()
    a = ev.score(index, preds(index, index.y), "test", n_boot=100)
    b = ev.score(index, preds(index, index.y), "test", n_boot=100)
    assert a["metrics"]["mae_kw"]["value"] == 0 and a["metrics"]["r2"]["value"] == 1
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert set(a["breakdowns"]["region"]) == {"SFO", "GSO"}


def test_missing_or_stale_predictions_fail():
    index = make_index()
    samples, node, p, y = preds(index, index.y)
    with pytest.raises(ValueError, match="Missing predictions"):
        ev.score(index, (samples[1:], node[1:], p[1:], y[1:]), "test", n_boot=10)
    with pytest.raises(ValueError, match="disagrees"):
        ev.score(index, (samples, node, p, y + 5), "test", n_boot=10)
    with pytest.raises(ValueError, match="Duplicate"):
        ev.score(index, (samples + samples[:1], np.r_[node, node[:1]], np.r_[p, p[:1]], None), "test", n_boot=10)


def test_train_nodes_do_not_affect_test_score():
    index = make_index()
    p = index.y.copy()
    p[5] = 1e6  # train node only
    assert ev.score(index, preds(index, p), "test", n_boot=10)["metrics"]["mae_kw"]["value"] == 0


def test_compare_is_antisymmetric():
    index = make_index()
    good, bad = index.y + 1, index.y + 10
    ab = ev.compare(index, preds(index, good), preds(index, bad), "test", n_boot=200)["metrics"]["mae_kw"]
    ba = ev.compare(index, preds(index, bad), preds(index, good), "test", n_boot=200)["metrics"]["mae_kw"]
    assert ab["a_minus_b"] == pytest.approx(-9) and ba["a_minus_b"] == pytest.approx(9)
    assert ab["p_a_better"] == 1 and ba["p_a_better"] == 0


def test_prediction_file_round_trip_and_registry(tmp_path):
    index = make_index()
    samples, node, p, y = preds(index, index.y + 1)
    path = ev.write_predictions(tmp_path / "p.csv.gz", samples, node, p, y)
    report = ev.score(index, ev.read_predictions(path), "test", n_boot=20, breakdowns=False)
    assert report["metrics"]["mae_kw"]["value"] == pytest.approx(1)
    for seed in (0, 1):
        ev.record(report, "toy", seed, path, results_dir=tmp_path / "results")
    text = ev.table(tmp_path / "results", "test")
    assert "| toy | release | test | 2 |" in text
    assert json.loads(next((tmp_path / "results").glob("*.json")).read_text())["model"] == "toy"


def test_sample_id_is_machine_independent():
    a = ev.sample_id("/Users/x/data/training_10h/samples/F/base_timeseries/season1_hour9/graph.pt")
    b = ev.sample_id("/home/y/ds/samples/F/base_timeseries/season1_hour9/graph.pt")
    assert a == b == "F/base_timeseries/season1_hour9"


def test_min_nodes_excludes_small_feeders():
    index = make_index()
    index.meta[2]["node_count"] = 5  # feeder B is tiny
    p = index.y.copy()
    p[3:5] += 100  # only B's nodes are wrong
    full = ev.score(index, preds(index, p), "test", n_boot=20, breakdowns=False)
    big = ev.score(index, preds(index, p), "test", n_boot=20, breakdowns=False, min_nodes=20)
    assert full["metrics"]["mae_kw"]["value"] == pytest.approx(40)
    assert big["metrics"]["mae_kw"]["value"] == 0 and big["feeders"] == 1 and big["min_feeder_nodes"] == 20


def test_label_bins():
    index = make_index()
    assert list(index.group_values("label_bin_kw")) == ["0-50", "0-50", "0-50", "0-50", "50-200", "0-50"]
    index.y[0] = 1000.0
    assert index.group_values("label_bin_kw")[0] == "1000+"


def test_holdout_results_are_recorded_and_tabled_separately(tmp_path):
    index = make_index()
    release = ev.score(index, preds(index, index.y + 1), "test", n_boot=10, breakdowns=False)
    index.splits_name = "holdout_GSO"
    holdout = ev.score(index, preds(index, index.y + 3), "test", n_boot=10, breakdowns=False)
    assert release["splits"] == "release" and holdout["splits"] == "holdout_GSO"
    a = ev.record(release, "m", 0, "p", results_dir=tmp_path)
    b = ev.record(holdout, "m", 0, "p", results_dir=tmp_path)
    assert "holdout_GSO" in b.name and "holdout" not in a.name
    assert "| 1 [" in ev.table(tmp_path, "test") and "| 3 [" in ev.table(tmp_path, "test", splits="holdout_GSO")
    # Same split scored for an in-distribution model stays a separate row.
    other = dict(holdout, trained_on="release")
    ev.record(other, "m", 0, "p", results_dir=tmp_path)
    text = ev.table(tmp_path, "test", splits="holdout_GSO")
    assert "| m | release |" in text and "| m | holdout_GSO |" in text


def test_unused_feeders_are_never_scored():
    index = make_index()
    index.split[index.feeder == 1] = "unused"  # feeder B
    p = index.y.copy()
    p[3:5] += 100
    report = ev.score(index, preds(index, p), "test", n_boot=10, breakdowns=False)
    assert report["feeders"] == 1 and report["metrics"]["mae_kw"]["value"] == 0
