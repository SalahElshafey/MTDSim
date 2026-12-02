"""Exercises the harness end to end with a real, small, bounded subprocess run."""
import json
import subprocess
import sys

import pytest

from conftest import REPRO_ROOT

RUN_EVAL = str(REPRO_ROOT / "scripts" / "run_eval.py")
REQUIRED_MANIFEST_KEYS = {
    "run_id", "started_at", "finished_at", "git", "python", "environment_lock", "model_path", "model_sha256", "seed",
    "network_nodes", "simulation_horizon", "attacker_configuration", "epsilon", "reward_configuration", "evaluation_settings",
    "termination_condition", "exit_status", "timed_out", "output_metrics_file", "termination_reason", "category",
    "compatibility_adaptations",
}
HISTORICAL_ROW_KEYS = {"Name", "mtd_interval", "MEF", "ASR", "time_to_compromise", "host_compromise_ratio", "network_size",
                       "total_number_of_ports", "attack_path_exposure", "ROA", "risk", "shortest_path_variability"}


def _run(tmp_path, epsilon, stall_limit, timeout=200, extra=()):
    out = tmp_path / "r"
    done = subprocess.run(
        [sys.executable, RUN_EVAL, "--config", "smoke_25n_h1000", "--category", "diagnostic_smoke", "--seed", "5", "--epsilon",
         str(epsilon), "--timeout", str(timeout), "--stall-limit", str(stall_limit), "--out", str(out), *extra],
        capture_output=True, text=True, timeout=timeout + 60,
    )
    assert out.exists(), done.stderr[-2000:]
    return out, json.loads((out / "manifest.json").read_text())


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("completed"), 1.0, 0)


def test_manifest_is_complete(completed_run):
    _, manifest = completed_run
    missing = REQUIRED_MANIFEST_KEYS - set(manifest)
    assert not missing, missing
    assert len(manifest["model_sha256"]) == 64


def test_epsilon_one_run_is_random_and_time_advances(completed_run):
    out, manifest = completed_run
    result = json.loads((out / "result.json").read_text())
    assert manifest["exit_status"] == 0 and result["final_sim_time"] == 1000.0
    assert set(result["tracer"]["branches"]) == {"random"}
    assert result["tracer"]["last_sim_time"] > 0


def test_metric_rows_follow_historical_schema(completed_run):
    out, _ = completed_run
    rows = json.loads((out / "result.json").read_text())["historical_schema_rows"]
    assert rows and all(set(row) == HISTORICAL_ROW_KEYS for row in rows)


def test_simulator_writes_stay_inside_the_run_folder(completed_run):
    out, _ = completed_run
    assert (out / "cwd" / "snapshots" / "network_25n.pkl").exists()


def test_stall_is_detected_and_bounded_at_epsilon_zero(tmp_path):
    out, manifest = _run(tmp_path, 0.0, 200)
    result = json.loads((out / "result.json").read_text())
    assert manifest["termination_reason"] == "stall_detected"
    assert manifest["exit_status"] == 42
    assert result["tracer"]["last_sim_time"] == 0.0
    assert result["tracer"]["actions"] == {"0": 201}
    assert set(result["tracer"]["branches"]) == {"greedy"}


def test_corrections_let_a_greedy_run_advance_time(tmp_path):
    out, manifest = _run(tmp_path, 0.0, 200, extra=("--corrections", "all"))
    result = json.loads((out / "result.json").read_text())
    assert manifest["corrections"] == {"no_action_waits": True, "register_once": True, "bounded_override": True}
    assert manifest["termination_reason"] == "simulation_returned"
    assert result["tracer"]["last_sim_time"] > 0
    assert result["tracer"]["max_same_time_run"] < 200


def test_invalid_category_is_rejected(tmp_path):
    done = subprocess.run(
        [sys.executable, RUN_EVAL, "--config", "smoke_25n_h1000", "--category", "Not-Valid", "--seed", "1",
         "--out", str(tmp_path / "r")],
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode != 0 and "category" in done.stderr
    assert not (tmp_path / "r").exists()
