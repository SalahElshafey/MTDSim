"""Shared helpers for the reproduction scripts. No simulator imports here."""
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPRO_ROOT = SCRIPTS_DIR.parent
REPO_ROOT = REPRO_ROOT.parent
RESULTS_ROOT = REPRO_ROOT / "results"
CONFIG_ROOT = REPRO_ROOT / "configs"

# Each category is its own folder under results/, and results from different categories are never pooled.
# These are the ones used so far; any other name made of lowercase letters, digits and underscores works too.
KNOWN_CATEGORIES = {
    "diagnostic_smoke": "small settings, execution checks only",
    "compat_adapted_reproduction": "historical settings and epsilon 1.0",
    "diagnostic_greedy": "epsilon 0 on the original code",
    "corrected_greedy": "epsilon 0 with the evaluation corrections switched on",
}
CATEGORY_PATTERN = re.compile(r"^[a-z0-9_]+$")

# Corrections that affect evaluation. log_decisions is left out because run_eval.py records decisions itself.
# Loop corrections only. scale_inputs is left out on purpose: the saved checkpoints were trained on
# raw inputs, so scaling would show them inputs they never saw.
EVALUATION_CORRECTIONS = ("no_action_waits", "register_once", "bounded_override")

HISTORICAL_EPSILON = 1.0  # execute_ai_model default; mtd_ai_simulation never overrides it


def check_category(name):
    if not CATEGORY_PATTERN.match(name):
        raise SystemExit(f"category must use lowercase letters, digits and underscores, e.g. one of {sorted(KNOWN_CATEGORIES)}")
    return name


def parse_corrections(text):
    """'none', 'all', or a comma-separated list of names from EVALUATION_CORRECTIONS."""
    if not text or text == "none":
        return {}
    names = EVALUATION_CORRECTIONS if text == "all" else tuple(n.strip() for n in text.split(",") if n.strip())
    unknown = set(names) - set(EVALUATION_CORRECTIONS)
    if unknown:
        raise SystemExit(f"unknown corrections {sorted(unknown)}; choose from {list(EVALUATION_CORRECTIONS)} or 'all'")
    return {name: True for name in names}

# The December 2024 merge (5c0d8e5) dropped two keyword arguments that mtd_ai_simulation
# passed to execute_ai_model at the commits that produced the stored results (602b9ff,
# eadc38d, bc180c6). Without them the committed function raises TypeError.
COMPATIBILITY_ADAPTATIONS = [
    "External wrapper forwards custom_strategies and static_degrade_factor from mtd_ai_simulation to "
    "execute_ai_model, as the call did at eadc38d. No repository file is modified.",
]


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=str)


def read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", "-c", "core.longpaths=true", *args], cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL
        ).decode(errors="replace").strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def git_info():
    """Commit, branch and any local changes to the simulator source."""
    source_paths = ["mtdnetwork", "experiments/run.py", "experiments/run_trials", "experiments/AI_model"]
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("branch", "--show-current"),
        "baseline_source_status": _git("status", "--short", "--", *source_paths),
        "full_status_line_count": len(_git("status", "--short").splitlines()),
    }


def python_info():
    return {"python": sys.version, "platform": platform.platform(), "executable": sys.executable}


def load_config(name_or_path):
    path = Path(name_or_path)
    if not path.exists():
        path = CONFIG_ROOT / f"{name_or_path}.json"
    config = read_json(path)
    config["_config_path"] = str(path)
    return config


def resolve_model(model):
    path = Path(model)
    return path if path.is_absolute() else REPO_ROOT / path
