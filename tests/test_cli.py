import json

import pytest

from fcicube.cli import main


def run(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_end_to_end(tmp_path, capsys, monkeypatch):
    raw, store = str(tmp_path / "raw"), str(tmp_path / "demo.zarr")
    code, out, _ = run(capsys, "demo-data", raw, "--slots", "3", "--factor", "16", "--chunks", "20", "--start", "2026-06-20T10:00Z")
    assert code == 0 and "3 synthetic" in out
    code, out, err = run(capsys, "search", "--local", raw, "--start", "2026-06-20T00:00Z", "--end", "2026-06-21T00:00Z")
    assert out.count("MTI1-FCI-FDHSI-FD-") == 3 and "3 products" in err
    code, out, _ = run(capsys, "init", "-s", store, "--bbox=-12,34,32,60", "--channels", "ir_105,vis_06", "--start", "2026-06-20T00:00Z")
    assert code == 0 and "2 channels" in out
    assert run(capsys, "init", "-s", store, "--bbox=-12,34,32,60")[0] == 1                 # exists
    code, out, _ = run(capsys, "ingest", "-s", store, "--local", raw, "--start", "2026-06-20T09:00Z", "--end", "2026-06-20T11:00Z", "--parallel", "2")
    assert code == 0 and out.count("ingested") >= 3
    code, out, _ = run(capsys, "info", "-s", store, "--json")
    d = json.loads(out)
    assert d["available"] == 3
    code, out, _ = run(capsys, "validate", "-s", store, "--deep")
    assert code == 0 and "ok: True" in out
    code, out, _ = run(capsys, "show", "-s", store)
    assert "ir_105" in out and "vis_06" in out
    tif = str(tmp_path / "ir.tif")
    assert run(capsys, "export-cog", "-s", store, "--channel", "ir_105", "--time", "2026-06-20T10:10Z", "--out", tif)[0] == 0
    assert run(capsys, "stac", "-s", store, "--out", str(tmp_path / "stac"), "--cog", tif)[0] == 0
    assert (tmp_path / "stac" / "collection.json").exists() and (tmp_path / "stac" / "ir.json").exists()
    assert run(capsys, "rechunk", "-s", store, "--target", str(tmp_path / "ts.zarr"), "--time-chunk", "6")[0] == 0
    code, out, err = run(capsys, "watch", "-s", store, "--local", raw, "--once", "--backfill-hours", "100000", "--latency-minutes", "0")
    assert code == 0


def test_cli_config(tmp_path, capsys, monkeypatch):
    raw = str(tmp_path / "raw")
    run(capsys, "demo-data", raw, "--slots", "1", "--factor", "16", "--chunks", "20")
    monkeypatch.setenv("CUBE_ROOT", str(tmp_path))
    cfg = tmp_path / "c.toml"
    cfg.write_text(f"""
[cube]
store = "${{CUBE_ROOT}}/conf.zarr"
bbox = [20, 35, 28, 42]
channels = ["ir_105"]
start = "2026-06-20T00:00Z"

[source]
type = "local"
paths = ["{raw}"]

[watch]
latency_minutes = 0
backfill_hours = 100000
""")
    # watch creates the cube from the config on first run
    code, out, err = run(capsys, "watch", "-c", str(cfg), "--once")
    assert code == 0, err
    code, out, _ = run(capsys, "info", "-c", str(cfg), "--json")
    assert json.loads(out)["available"] == 1


def test_cli_errors(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["info"])                                    # no store
    assert run(capsys, "info", "-s", str(tmp_path / "nope.zarr"))[0] == 1
    with pytest.raises(SystemExit):
        main(["init", "-s", str(tmp_path / "x.zarr"), "--bbox", "1,2,3"])


def test_cli_report(tmp_path, capsys):
    raw, store = str(tmp_path / "raw"), str(tmp_path / "r.zarr")
    run(capsys, "demo-data", raw, "--slots", "2", "--factor", "16", "--chunks", "20")
    run(capsys, "init", "-s", store, "--bbox=-12,34,32,60", "--start", "2026-06-20T10:00Z")
    run(capsys, "ingest", "-s", store, "--local", raw, "--start", "2026-06-20T10:00Z", "--end", "2026-06-20T10:10Z")
    code, out, _ = run(capsys, "report", "-s", store, "--out", str(tmp_path / "RESULTS.md"))
    assert code == 0 and "less downloaded" in (tmp_path / "RESULTS.md").read_text()
    code, out, _ = run(capsys, "report", "-s", store, "--json")
    assert json.loads(out)["ingest"]["slots"] == 2
