import json

from mini_shard_clr.benchmark import BenchmarkConfig, main, run_benchmark


def test_small_benchmark_report_contract():
    report = run_benchmark(
        BenchmarkConfig(
            rows=40, dim=24, negatives_per_row=6, shards=3, duplicate_every=2,
            chunk_size=8, repeats=2, warmup=0, seed=11, num_threads=2,
        )
    )
    assert set(report) >= {
        "config", "merge", "correctness", "serial", "batched", "speedup",
        "memory_reduction", "memory_method", "requirements", "all_requirements_met",
    }
    assert report["config"]["rows"] == 40
    assert report["batched"]["chunks"] == 5
    assert report["memory_method"] == "modeled_incremental_tensor_bytes"
    assert report["requirements"]["loss_relative_error_below_1e_5"] is True
    assert report["requirements"]["grad_relative_error_below_1e_5"] is True
    assert report["requirements"]["peak_memory_at_least_20pct_lower"] is True
    assert report["memory_reduction"] >= 0.20
    assert report["serial"]["peak_bytes"] > report["batched"]["peak_bytes"]


def test_default_acceptance_config_meets_all_gates():
    report = run_benchmark(BenchmarkConfig())
    assert report["all_requirements_met"] is True, json.dumps(report["requirements"], indent=2)
    assert report["speedup"] >= 1.5
    assert report["memory_reduction"] >= 0.20
    assert report["correctness"]["loss_relative_error"] < 1e-5
    assert report["correctness"]["grad_relative_error"] < 1e-5


def test_cli_json_emits_parseable_report(capsys):
    rc = main([
        "--rows", "24", "--dim", "16", "--negatives-per-row", "4", "--shards", "2",
        "--duplicate-every", "2", "--chunk-size", "4", "--repeats", "1", "--warmup", "0",
        "--seed", "3", "--num-threads", "2", "--json",
    ])
    assert rc == 0 or rc == 1  # tiny config may or may not clear the throughput gate
    report = json.loads(capsys.readouterr().out)
    assert report["config"]["seed"] == 3
    assert "all_requirements_met" in report


def test_cli_output_file(tmp_path):
    out = tmp_path / "report.json"
    rc = main([
        "--rows", "24", "--dim", "16", "--negatives-per-row", "4", "--shards", "2",
        "--chunk-size", "4", "--repeats", "1", "--warmup", "0", "--num-threads", "2",
        "--output", str(out),
    ])
    assert out.exists()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["config"]["rows"] == 24
    assert rc in (0, 1)
