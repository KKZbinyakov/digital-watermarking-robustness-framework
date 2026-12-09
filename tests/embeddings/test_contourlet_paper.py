"""Recompute the selected Akhaee semi-blind experiments and compare with the paper.

This long standalone scientific test is intentionally outside the fast CI selection,
like test_dct.py, test_dwt.py and test_dft.py.
"""

import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

from ._paper_support import assert_max_delta, csv_rows, finite, index_rows, sha256

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "examples/pipeline/contourlet_paper_reproduction_manifest.yaml"
RUNNER = ROOT / "tests/data_embed/contourlet_paper_runner.py"
IMAGES = ("Baboon", "Barbara", "Map", "Bridge", "Couple")


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    prior = os.environ.get("CONTOURLET_PAPER_EVIDENCE_DIR")
    result_dir = Path(prior).resolve() if prior else tmp_path_factory.mktemp("contourlet_paper_run")
    if not prior:
        command = [
            sys.executable,
            "-u",
            str(RUNNER),
            "--config",
            str(SPEC),
            "--output-dir",
            str(result_dir),
            "--workers",
            str(min(8, os.cpu_count() or 1)),
        ]
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        completed = subprocess.run(
            command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=14400, check=False
        )
        assert completed.returncode == 0, (
            f"Contourlet paper reproduction failed (exit {completed.returncode})\n"
            f"stdout:\n{completed.stdout[-12000:]}\nstderr:\n{completed.stderr[-12000:]}"
        )
    assert {path.name for path in result_dir.iterdir()} == set(spec["experiment"]["outputs"])
    observations = csv_rows(result_dir, "observations.csv")
    summary = index_rows(csv_rows(result_dir, "summary.csv"), ("group", "image", "x", "length"))
    manifest = json.loads((result_dir / "manifest.json").read_text(encoding="utf-8"))
    return spec, observations, summary, manifest


def test_fresh_sources_and_inputs(evidence):
    spec, observations, _, manifest = evidence
    experiment = spec["experiment"]
    assert manifest["run_kind"] == "test_Contourlet"
    assert manifest["seed"] == experiment["seed"] == 2010
    assert manifest["repeats"] == experiment["repeats"] == 20
    assert manifest["quick"] is False
    assert manifest["observations"] == len(observations)
    assert manifest["config_sha256"] == sha256(SPEC)
    assert manifest["runner_sha256"] == sha256(RUNNER)
    assert manifest["source_sha256"] == sha256(ROOT / experiment["source"])
    assert manifest["helper_sha256"] == sha256(ROOT / "dwarf/ready_solutions/utils/embedding_utils_pyx.pyx")
    dependency_paths = {
        "embedding_utils_pyx": "dwarf/ready_solutions/utils/embedding_utils_pyx.pyx",
        "awgn": "dwarf/ready_solutions/attack_solutions/noise/awgn.py",
        "jpeg": "dwarf/ready_solutions/attack_solutions/compression/jpeg.py",
        "salt_and_pepper": "dwarf/ready_solutions/attack_solutions/noise/salt_and_pepper.py",
        "scaling": "dwarf/ready_solutions/attack_solutions/geometric/scaling.py",
        "rotation": "dwarf/ready_solutions/attack_solutions/geometric/rotation.py",
        "rotation_mse": "dwarf/ready_solutions/expertise_solutions/robustness/contourlet_rotation_mse.py",
    }
    assert manifest["dependency_sha256"] == {name: sha256(ROOT / path) for name, path in dependency_paths.items()}
    assert tuple(manifest["inputs"]) == IMAGES
    for name in IMAGES:
        host = experiment["hosts"][name]
        assert manifest["inputs"][name] == host
        assert sha256(ROOT / experiment["images_dir"] / host["file"]) == host["sha256"]
    assert sha256(Path(manifest["pycontourlet_file"])) == manifest["pycontourlet_sha256"]


@pytest.mark.parametrize(
    "group,reference,x_key,y_key,limit_key",
    [
        ("awgn", "figure11a_awgn_approx", "noise_sigma_levels", "ber_percent", "figure11a_awgn_ber_pp"),
        ("jpeg", "figure11b_jpeg_approx", "qualities", "ber_percent", "figure11b_jpeg_ber_pp"),
        ("salt", "tableI_salt_pepper", "density_percent", "ber_percent", "tableI_salt_ber_pp"),
        ("scaling", "tableIII_scaling", "factors", "ber_percent", "tableIII_scaling_ber_pp"),
        ("tableII", "tableII_rotation", "angles_degrees", "ber_percent", "tableII_rotation_ber_pp"),
    ],
)
def test_published_attack_points(evidence, group, reference, x_key, y_key, limit_key):
    spec, _, summary, _ = evidence
    article = spec["reference"][reference]
    expected = {(name, x) for name in IMAGES for x in article[x_key]}
    measured = {(row["image"], float(row["x"])) for row in summary.values() if row["group"] == group}
    assert measured == expected
    for name in IMAGES:
        for i, x in enumerate(article[x_key]):
            assert finite(summary[group, name, str(x), ""]["article"]) == article[y_key][name][i]
    assert_max_delta(
        (
            (f"{name}/{x}", summary[group, name, str(x), ""]["measured"], article[y_key][name][i])
            for name in IMAGES
            for i, x in enumerate(article[x_key])
        ),
        spec["agreement"][limit_key],
        f"Akhaee {reference} BER (percentage points)",
    )


def test_figure9_psnr(evidence):
    spec, _, summary, _ = evidence
    paper = spec["reference"]["figure9_psnr_db"]
    assert_max_delta(
        ((name, summary["figure9", name, "0", ""]["measured"], paper[name]) for name in IMAGES),
        spec["agreement"]["figure9_psnr_db"],
        "Akhaee Figure 9 PSNR (dB)",
    )
    for name in IMAGES:
        assert int(summary["figure9", name, "0", ""]["count"]) == 20
        assert finite(summary["figure9", name, "0", ""]["article"]) == paper[name]


def test_comparison_tables(evidence):
    spec, _, summary, _ = evidence
    for group, section, x_key, limit_key in (
        ("tableIV", "tableIV_jpeg_64bit", "qualities", "tableIV_jpeg_64bit_ber_pp"),
        ("tableV", "tableV_rotation_64bit", "angles_degrees", "tableV_rotation_64bit_ber_pp"),
    ):
        paper = spec["reference"][section]
        assert_max_delta(
            (
                (str(x), summary[group, "Baboon", str(x), ""]["measured"], paper["proposed_ber_percent"][i])
                for i, x in enumerate(paper[x_key])
            ),
            spec["agreement"][limit_key],
            f"Akhaee {section} BER (percentage points)",
        )
    assert all(
        int(summary["tableIV", "Baboon", str(x), ""]["count"]) == 20
        for x in spec["reference"]["tableIV_jpeg_64bit"]["qualities"]
    )
    assert all(
        int(summary["tableV", "Baboon", str(x), ""]["count"]) == 1
        for x in spec["reference"]["tableV_rotation_64bit"]["angles_degrees"]
    )


def test_capacity_and_angle_search_evidence(evidence):
    spec, observations, summary, _ = evidence
    grid = spec["experiment"]["attack_grid"]
    capacities = [row for row in summary.values() if row["group"] == "capacity"]
    assert len(capacities) == len(IMAGES) * len(grid["capacity_lengths"]) * len(grid["capacity_sigma"])
    assert all(int(row["count"]) == 2 and 0 <= finite(row["measured"]) <= 100 for row in capacities)
    assert len([row for row in summary.values() if row["group"] == "figure15"]) == len(grid["capacity_lengths"])
    angles = [row for row in observations if row["group"] == "figure12"]
    assert {(row["image"], float(row["x"])) for row in angles} == {("Couple", 27), ("Barbara", -31)}
    for row in angles:
        assert len(json.loads(row["coarse"])) == 18
        assert len(json.loads(row["fine"])) == 21
    assert len([row for row in summary.values() if row["group"] == "figure12_coarse"]) == 36
    assert len([row for row in summary.values() if row["group"] == "figure12_fine"]) == 42
    noisy_64bit = [row for row in summary.values() if row["group"] == "figure14" and row["image"] == "Baboon"]
    assert len(noisy_64bit) == len(grid["comparison_awgn_sigma"])
    assert all(int(row["count"]) == 20 and math.isfinite(finite(row["attacked_psnr_db_mean"])) for row in noisy_64bit)


@pytest.mark.parametrize(
    "group,section,x_key,y_key,limit_key",
    [
        ("figure10", "figure10_capacity_approx", "noise_sigma_levels", "bits", "figure10_capacity_bits"),
        ("figure13", "figure13_awgn_approx", "noise_sigma_levels", "ber_percent", "figure13_awgn_ber_pp"),
    ],
)
def test_aggregate_figures(evidence, group, section, x_key, y_key, limit_key):
    spec, _, summary, _ = evidence
    paper = spec["reference"][section]
    xs = paper[x_key] if group == "figure10" else paper[x_key][1:]
    assert_max_delta(
        ((str(x), summary[group, "average", str(x), ""]["measured"], paper[y_key][paper[x_key].index(x)]) for x in xs),
        spec["agreement"][limit_key],
        f"Akhaee {section}",
    )


def test_averaging_protocol(evidence):
    _, observations, summary, _ = evidence
    counts = defaultdict(int)
    for row in observations:
        key = (row["group"], row["image"], str(float(row["x"])), row.get("length", ""))
        counts[key] += 1
        if row.get("ber_pct"):
            assert 0 <= finite(row["ber_pct"]) <= 100
    for row in summary.values():
        key = (row["group"], row["image"], str(float(row["x"])), row["length"])
        if row["group"] not in {"figure10", "figure13", "figure15", "figure12_coarse", "figure12_fine"}:
            assert counts[key] == int(row["count"])
        assert math.isfinite(finite(row["measured"]))
