"""Run the frequency-method examples through the public pipeline CLI."""

import hashlib
import json
import math
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from dwarf.pipeline_core.case_builder import Case_Builder
from dwarf.pipeline_core.config_loader import load_experiment_config

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "examples" / "pipeline"
PROTOCOLS = PROFILES
PROFILE_CASES = {"dct": (4, 37), "dwt": (4, 36), "dft": (3, 23)}
SMOKE_ATTACKS = {"dct": "jpeg", "dwt": "awgn-10", "dft": "jpeg2000"}
SMOKE_HOSTS = {"dct": "Airplane", "dwt": "Peppers", "dft": "Lena"}


@pytest.mark.parametrize("method", PROFILE_CASES)
def test_profile_uses_paper_hosts_and_expands_to_expected_cases(method):
    config = load_experiment_config(PROFILES / f"{method}.yaml")
    protocol = yaml.safe_load((PROTOCOLS / f"{method}_paper_reproduction_manifest.yaml").read_text(encoding="utf-8"))
    expected_images, cases_per_image = PROFILE_CASES[method]

    hosts = protocol["experiment"]["hosts"]
    assert len(hosts) == expected_images
    assert {path.name for path in config.dataset.path.iterdir() if path.suffix in config.dataset.extensions} == {
        host["file"] for host in hosts.values()
    }
    for host in hosts.values():
        image = config.dataset.path / host["file"]
        assert hashlib.sha256(image.read_bytes()).hexdigest() == host["sha256"]
    assert Case_Builder(config).count_cases() == cases_per_image
    assert len(config.embeddings) == 1 and config.embeddings[0].name == method.upper()

    if method == "dct":
        watermark = protocol["experiment"]["watermark"]
        with Image.open(ROOT / watermark["file"]) as source:
            expected = (np.asarray(source.convert("L")) < watermark["threshold"]).astype(np.uint8)
        assert config.watermark.bits == "".join(map(str, expected.ravel()))
        assert config.embeddings[0].embedding.color_mode == "YCbCr"
        assert config.embeddings[0].extraction.color_mode == "YCbCr"
    else:
        assert config.watermark.length == protocol["experiment"]["watermark"]["bit_count"]
        assert config.dataset.preprocessing.color_mode == "L"


@pytest.mark.parametrize("method", PROFILE_CASES)
def test_profile_completes_clean_and_attacked_case_via_cli(method, tmp_path):
    protocol = yaml.safe_load((PROTOCOLS / f"{method}_paper_reproduction_manifest.yaml").read_text(encoding="utf-8"))
    profile = yaml.safe_load((PROFILES / f"{method}.yaml").read_text(encoding="utf-8"))
    profile["dataset"]["path"] = str(ROOT / protocol["experiment"]["images_dir"])
    profile["dataset"]["include"] = [protocol["experiment"]["hosts"][SMOKE_HOSTS[method]]["file"]]
    profile["output"]["directory"] = str(tmp_path / "results")
    selected = ["clean", SMOKE_ATTACKS[method]]
    profile["attack_scenarios"] = [
        scenario for scenario in profile["attack_scenarios"] if scenario["id"] in selected
    ]
    attack = profile["attack_scenarios"][1]["steps"][0]
    for name, values in attack["params"].get("grid", {}).items():
        attack["params"]["grid"][name] = values[:1]

    config_path = tmp_path / f"{method}.yaml"
    config_path.write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--config", str(config_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Completed 2 cases." in completed.stdout

    with sqlite3.connect(tmp_path / "results" / "results.sqlite3") as connection:
        rows = list(connection.execute("SELECT status, result_json, error FROM cases"))
    assert len(rows) == 2
    expected_metrics = {metric["id"] for metric in profile["metrics"]}
    embedding_metrics = {metric["id"] for metric in profile["metrics"] if metric["checkpoint"] == "after_embedding"}
    qualities = []
    for status, result_json, error in rows:
        assert (status, error) == ("done", None)
        metrics = json.loads(result_json)["metrics"]
        assert set(metrics) == expected_metrics
        for item in metrics.values():
            assert math.isfinite(item["value"]) and item["value"] >= 0
        assert 0 <= metrics["ber"]["value"] <= 1
        qualities.append({name: metrics[name]["value"] for name in embedding_metrics})
    assert qualities[0] == qualities[1]
