"""Direct and pipeline checks for semi-blind Akhaee Contourlet watermarking."""

import hashlib
import json
import math
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import yaml
from dwarf.ready_solutions.embedding_solutions.frequency.contourlet import Contourlet
from PIL import Image, ImageOps

from dwarf.pipeline_core.case_builder import Case_Builder
from dwarf.pipeline_core.config_loader import load_experiment_config

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "examples" / "pipeline"


def test_asuka_png_round_trip_uses_separate_side_information(tmp_path):
    with Image.open(ROOT / "Asuka.jpg") as image:
        host = np.asarray(ImageOps.fit(image.convert("L"), (512, 512)), dtype=np.uint8)
    original = host.copy()
    bits = np.random.default_rng(2010).integers(0, 2, size=128, dtype=np.uint8)
    watermark = bits.copy()

    marked, key = Contourlet.embedding(input_image=host, watermark_bits=bits, a3=1.6)
    path = tmp_path / "marked.png"
    Image.fromarray(marked).save(path)
    with Image.open(path) as image:
        received = np.asarray(image, dtype=np.uint8)

    decoded = Contourlet.extraction(input_image=received, side_info=key, num_bits=128)
    np.testing.assert_array_equal(decoded, bits)
    np.testing.assert_array_equal(host, original)
    np.testing.assert_array_equal(bits, watermark)
    assert marked.shape == host.shape and marked.dtype == np.uint8
    assert decoded.dtype == np.int8
    assert int(key["block_mask"].sum()) == 128
    assert key["directions"].shape == (128,)
    assert np.all(key["beta"] > 0) and np.all(key["sigma_x"] > 0)


def test_dct_style_ycbcr_keeps_chroma_and_requires_valid_key():
    rng = np.random.default_rng(42)
    image = np.empty((64, 64, 3), dtype=np.float64)
    image[:, :, 0] = rng.uniform(20, 235, (64, 64))
    image[:, :, 1:] = rng.normal(0, 20, (64, 64, 2))
    image.flags.writeable = False
    bits = np.array([0, 1, 1, 0, 1, 0], dtype=np.uint8)

    result = Contourlet.embedding(input_image=image, watermark_bits=bits, return_details=True)
    assert set(result) == {"embedded_image", "side_info"}
    marked, key = result["embedded_image"], result["side_info"]
    np.testing.assert_array_equal(marked[:, :, 1:], image[:, :, 1:])
    np.testing.assert_array_equal(Contourlet.extraction(input_image=marked, side_info=key), bits)
    with pytest.raises(TypeError, match="return_details"):
        Contourlet.embedding(input_image=image, watermark_bits=bits, return_details="true")

    bad_key = dict(key, image_shape=(32, 32))
    try:
        Contourlet.extraction(input_image=marked, side_info=bad_key)
    except ValueError as error:
        assert "image_shape" in str(error)
    else:
        raise AssertionError("an incompatible side-information key was accepted")


def test_barbara_128_bit_clean_round_trip_with_regularized_detector():
    with Image.open(ROOT / "tests/data_embed/images/Contourlet_Akhaee2010/barbara.bmp") as image:
        host = np.asarray(image.convert("L"), dtype=np.uint8)
    bits = np.random.default_rng(np.random.SeedSequence([2010, 1, 0, 0])).integers(0, 2, size=128, dtype=np.uint8)
    marked, key = Contourlet.embedding(input_image=host, watermark_bits=bits, a3=1.6)
    decoded = Contourlet.extraction(input_image=marked, side_info=key)
    np.testing.assert_array_equal(decoded, bits)
    np.testing.assert_array_equal(
        Contourlet.extraction(input_image=marked, side_info=key, noise_std=np.zeros(bits.size)), bits
    )
    np.testing.assert_array_equal(
        Contourlet.extraction(input_image=marked, side_info=key, coefficient_gain=np.ones(bits.size)), bits
    )
    with pytest.raises(ValueError, match="coefficient_gain"):
        Contourlet.extraction(input_image=marked, side_info=key, coefficient_gain=0)
    with pytest.raises(ValueError, match="coefficient_gain"):
        Contourlet.extraction(input_image=marked, side_info=key, coefficient_gain=np.ones(bits.size - 1))


def test_pipeline_profile_uses_five_study_images_and_expands_cases():
    config = load_experiment_config(PROFILES / "contourlet.yaml")
    manifest = yaml.safe_load((PROFILES / "contourlet_paper_reproduction_manifest.yaml").read_text(encoding="utf-8"))
    experiment = manifest["experiment"]
    reference = manifest["reference"]
    images = {path.name: path for path in config.dataset.path.glob("*.bmp")}

    assert experiment["algorithm"] == "Contourlet"
    assert set(images) == {host["file"] for host in experiment["hosts"].values()}
    for name, image in images.items():
        expected_hash = next(host["sha256"] for host in experiment["hosts"].values() if host["file"] == name)
        assert hashlib.sha256(image.read_bytes()).hexdigest() == expected_hash
    assert config.dataset.preprocessing.color_mode == "L"
    assert config.watermark.length == experiment["watermark"]["bit_count"] == 128
    assert len(config.embeddings) == 1 and config.embeddings[0].name == "Contourlet"
    assert config.embeddings[0].embedding.params.fixed["a3"] == experiment["embedding"]["a3"]
    assert config.embeddings[0].embedding.params.fixed["return_details"] is experiment["embedding"]["return_details"]

    scenarios = {scenario.id: scenario for scenario in config.attack_scenarios}
    assert list(scenarios["salt-pepper"].steps[0].params.grid["density"]) == [
        density / 100 for density in reference["tableI_salt_pepper"]["density_percent"]
    ]
    assert list(scenarios["rotation"].steps[0].params.grid["angle"]) == reference["tableII_rotation"]["angles_degrees"]
    assert list(scenarios["scaling"].steps[0].params.grid["factor"]) == reference["tableIII_scaling"]["factors"]
    assert list(scenarios["jpeg"].steps[0].params.grid["quality"]) == reference["figure11b_jpeg_approx"]["qualities"]
    assert list(scenarios["awgn"].steps[0].params.grid["sigma"]) == pytest.approx(
        [level / 255 for level in reference["figure11a_awgn_approx"]["noise_sigma_levels"]]
    )
    assert Case_Builder(config).count_cases() == 42


def test_pipeline_passes_side_info_to_clean_and_attacked_extraction(tmp_path):
    profile_path = PROFILES / "contourlet.yaml"
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    profile["dataset"]["path"] = str((profile_path.parent / profile["dataset"]["path"]).resolve())
    profile["dataset"]["include"] = ["barbara.bmp"]
    profile["output"]["directory"] = str(tmp_path / "results")
    profile["output"]["overwrite"] = True
    profile["attack_scenarios"] = [
        scenario for scenario in profile["attack_scenarios"] if scenario["id"] in {"clean", "jpeg"}
    ]
    profile["attack_scenarios"][1]["steps"][0]["params"]["grid"]["quality"] = [80]

    config_path = tmp_path / "contourlet.yaml"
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

    with closing(sqlite3.connect(tmp_path / "results" / "results.sqlite3")) as connection:
        rows = list(connection.execute("SELECT status, result_json, error FROM cases"))
        paths = dict(connection.execute("SELECT path_id, operations_json FROM operation_paths"))
    assert len(rows) == 2
    clean_ber = []
    attacked_ber = []
    for status, result_json, error in rows:
        assert (status, error) == ("done", None)
        metrics = json.loads(result_json)["metrics"]
        assert set(metrics) == {metric["id"] for metric in profile["metrics"]}
        assert math.isfinite(metrics["ber"]["value"])
        assert 0 <= metrics["ber"]["value"] <= 1
        assert math.isfinite(metrics["embedding-psnr"]["value"])
        assert 0 < metrics["embedding-q"]["value"] <= 1
        operations = json.loads(paths[metrics["ber"]["path_id"]])
        target = attacked_ber if any(operation[0] == "attack" for operation in operations) else clean_ber
        target.append(metrics["ber"]["value"])
    assert clean_ber == [0.0]
    assert len(attacked_ber) == 1
