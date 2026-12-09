from io import BytesIO
from pathlib import Path

import pytest

from solar_hc.batch.inventory import choose_feeders, number
from solar_hc.batch.runner import report, run
from solar_hc.batch.worker import sample_buses
from solar_hc.common import paths, read_json
from solar_hc.source import download, verify


def test_depth_sample_is_reproducible_distinct_and_covers_near_far_customers():
    graph = {"nodes": [{"name": f"bus{i}", "depth": i, "is_load": True} for i in range(30)]}
    assert sample_buses(graph, 3, 224) == ["bus0", "bus14", "bus29"]
    assert sample_buses(graph, 3, 224) == sample_buses({"nodes": list(reversed(graph["nodes"]))}, 3, 224)
    assert len(sample_buses(graph, None, 224)) == 30


def test_topology_download_cannot_be_mistaken_for_complete_data_and_cache_is_shared(tmp_path, monkeypatch):
    objects = {"Master.dss": b"Redirect LoadShapes.dss\n", "LoadShapes.dss": b"new loadshape.x mult=(file=profile.csv)\n", "profile.csv": b"0.5\n1\n"}
    calls = []
    def fetch(url, **kwargs):
        key = url.rsplit("/", 1)[-1]
        calls.append(key)
        return BytesIO(objects[key])
    monkeypatch.setattr("urllib.request.urlopen", fetch)
    config = {"data_dir": str(tmp_path), "feeder_id": "first", "source_prefix": "test/",
              "master_key": "Master.dss", "shared_cache_dir": str(tmp_path / "cache")}
    download(config, include_profiles=False)
    assert "profile.csv" not in calls
    with pytest.raises(ValueError, match="Only topology"):
        verify(config)
    download(config)
    assert verify(config)["includes_profiles"]
    before = len(calls)
    second = {**config, "feeder_id": "second"}
    download(second)
    assert len(calls) == before
    first_path = paths(config)[0] / "profile.csv"
    second_path = paths(second)[0] / "profile.csv"
    assert first_path.read_bytes() == second_path.read_bytes()


def test_persistent_http_transport_reuses_and_closes_thread_sessions(tmp_path, monkeypatch):
    import requests
    objects = {"Master.dss": b"redirect Shapes.dss\n", "Shapes.dss": b"new loadshape.x mult=(file=p.csv) qmult=(file=q.csv)\n",
               "p.csv": b"1\n", "q.csv": b"0.5\n"}
    sessions, calls = [], []
    class Response:
        def __init__(self, body): self.content = body; self.headers = {"Content-Length": str(len(body))}
        def iter_content(self, chunk_size=1): yield self.content
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
    class Session:
        def __init__(self): self.closed = False; sessions.append(self)
        def get(self, url, **kwargs):
            key = url.rsplit("/", 1)[-1]; calls.append(key); return Response(objects[key])
        def close(self): self.closed = True
    monkeypatch.setattr(requests, "Session", Session)
    config = {"data_dir": str(tmp_path), "feeder_id": "one", "source_prefix": "test/", "master_key": "Master.dss",
              "reuse_http_connections": True, "download_workers": 2}
    download(config)
    assert len(calls) == 4
    assert 1 <= len(sessions) <= 2
    assert all(session.closed for session in sessions)
    assert verify(config)["includes_profiles"]


def test_selection_handles_nonfinite_metrics_and_keeps_requested_environment(tmp_path):
    (tmp_path / "sfo-2016-metrics.csv").write_text(
        'Feeder Name,Total Number of Customers,Percentage of Rural Customers,Number of Closed Loops,Nominal Voltage of Source (kV)\n'
        'p1uhs0_1247--p1udt1,50,0,0,12.47\n'
        'p1uhs0_1247--p1udt2,-nan(ind),0,0,12.47\n'
        'p1rhs0_1247--p1rdt1,50,100,0,12.47\n')
    settings = {"inventory_dir": str(tmp_path), "seed": 224, "strata": [
        {"name": f"sfo-{environment}-small", "region": "SFO", "environment": environment,
         "size": "small", "min_customers": 25, "max_customers": 100, "target_customers": 50}
        for environment in ("urban", "rural")]}
    selected = choose_feeders(settings)["feeders"]
    assert [item["environment"] for item in selected] == ["urban", "rural"]
    assert len({item["feeder_id"] for item in selected}) == 2
    assert number("-nan(ind)") is None


def test_reports_exclude_failed_graphs_and_completed_jobs_are_skipped(tmp_path, monkeypatch):
    graph = tmp_path / "graph.pt"
    graph.write_bytes(b"saved tensors")
    metadata = {"region": "SFO", "environment": "urban", "size_group": "small", "source_customers": 50,
                "feeder_id": "physical-one", "scenario": "base_timeseries"}
    result = {"usable": True, "graph_path": str(graph), "snapshot_id": "fingerprint",
              "summary": {"candidate_buses": 50, "processed_buses": 3, "valid_labels": 3, "pending_buses": 47}}
    manifest = {"settings": {"output_dir": str(tmp_path), "seed": 224}, "jobs": [
        {"job_id": "good", "metadata": metadata, "status": "sample_complete", "attempts": [{"wall_seconds": 2}], "result": result},
        {"job_id": "bad", "metadata": {**metadata, "feeder_id": "physical-two"}, "status": "excluded_topology",
         "attempts": [{"wall_seconds": 1}], "result": {"usable": False, "error": {"message": "cycle"}}}]}
    summary = report(manifest)
    assert summary["usable_graphs"] == 1 and summary["valid_labels"] == 3
    assert read_json(tmp_path / "splits.json")["train"] == ["physical-one"]
    assert read_json(tmp_path / "dataset_manifest.json")["graphs"][0]["all_customer_buses_labeled"] is False
    monkeypatch.setattr("solar_hc.batch.runner.plan", lambda settings: manifest)
    monkeypatch.setattr("solar_hc.batch.runner.subprocess.Popen", lambda *args, **kwargs: pytest.fail("Completed/excluded jobs must not rerun"))
    assert run(manifest["settings"])["usable_graphs"] == 1
