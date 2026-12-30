"""Recompute the selected Akhaee 2010 semi-blind profile from current sources.

Run from the repository root with ``python tests/data_embed/contourlet_paper_runner.py
--config examples/pipeline/contourlet_paper_reproduction_manifest.yaml
--output-dir runs_contourlet/paper``. The paper profile is intentionally separate
from the pipeline YAML: its tuned detector, projection, and rotation rules were
validated locally and are not claimed to be specified by the article.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pycontourlet.PyContourlet as ct  # noqa: N813 - upstream module name
import yaml
from PIL import Image
from scipy.special import gammaln, logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ALGORITHM = None
SPEC = None
H, G = ct.pfilters("9-7")
IMAGES = ("Baboon", "Barbara", "Map", "Bridge", "Couple")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_backend(backend: Path, spec: dict) -> None:
    """Load exactly the extensions compiled from this checkout, not stale .pyd files."""
    global ALGORITHM, SPEC
    SPEC = spec
    importlib.import_module("dwarf")
    for package, relative in (
        ("dwarf.ready_solutions", "dwarf/ready_solutions"),
        ("dwarf.ready_solutions.utils", "dwarf/ready_solutions/utils"),
        ("dwarf.ready_solutions.embedding_solutions", "dwarf/ready_solutions/embedding_solutions"),
        ("dwarf.ready_solutions.embedding_solutions.frequency", "dwarf/ready_solutions/embedding_solutions/frequency"),
    ):
        module = types.ModuleType(package)
        module.__path__ = [str(ROOT / relative)]
        sys.modules[package] = module
    for full_name, stem in (
        ("dwarf.ready_solutions.utils.embedding_utils_pyx", "embedding_utils_pyx"),
        ("dwarf.ready_solutions.embedding_solutions.frequency.contourlet", "contourlet"),
    ):
        matches = [p for p in backend.rglob(stem + "*") if p.suffix in (".pyd", ".so")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one compiled {stem} in {backend}; got {len(matches)}")
        module_spec = importlib.util.spec_from_file_location(full_name, matches[0])
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[full_name] = module
        module_spec.loader.exec_module(module)
    from dwarf.ready_solutions.embedding_solutions.frequency.contourlet import Contourlet

    ALGORITHM = Contourlet


def load_host(name: str) -> np.ndarray:
    experiment = SPEC["experiment"]
    host = experiment["hosts"][name]
    path = ROOT / experiment["images_dir"] / host["file"]
    if sha256(path) != host["sha256"]:
        raise ValueError(f"Host hash mismatch: {path}")
    with Image.open(path) as image:
        result = np.asarray(image.convert("L"), dtype=np.uint8)
    if result.shape != tuple(experiment["image_shape"]):
        raise ValueError(f"Unexpected host shape: {path}: {result.shape}")
    return result


def rgb(image: np.ndarray) -> np.ndarray:
    return np.repeat(image[:, :, None], 3, axis=2)


def gray(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image[:, :, 0])


def bits_for(name: str, repeat: int, length: int, family: int = 0) -> np.ndarray:
    seed = np.random.SeedSequence([SPEC["experiment"]["seed"], IMAGES.index(name), repeat, family])
    return np.random.default_rng(seed).integers(0, 2, size=length, dtype=np.uint8)


def seed_for(name: str, repeat: int, stage: int, index: int) -> int:
    seed = np.random.SeedSequence([SPEC["experiment"]["seed"], IMAGES.index(name), repeat, stage, index])
    return int(seed.generate_state(1)[0])


def psnr(source: np.ndarray, candidate: np.ndarray) -> float:
    from dwarf.ready_solutions.expertise_solutions.imperceptibility.psnr import PSNR

    return float(PSNR.expertise(original_image=rgb(source), distorted_image=rgb(candidate)))


def ber(bits: np.ndarray, recovered: np.ndarray) -> float:
    return 100 * float(np.mean(np.asarray(bits) != np.asarray(recovered)))


def attack_awgn(marked: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    from dwarf.ready_solutions.attack_solutions.noise.awgn import AWGN

    if sigma == 0:
        return marked
    return gray(AWGN.attack(input_image=rgb(marked), sigma=sigma / 255, seed=seed))


def attack_jpeg(marked: np.ndarray, quality: int) -> np.ndarray:
    from dwarf.ready_solutions.attack_solutions.compression.jpeg import Jpeg

    return gray(Jpeg.attack(input_image=rgb(marked), quality=quality, grayscale=True))


def attack_salt(marked: np.ndarray, density: int, seed: int) -> np.ndarray:
    from dwarf.ready_solutions.attack_solutions.noise.salt_and_pepper import Salt_and_Pepper

    return gray(Salt_and_Pepper.attack(input_image=rgb(marked), density=density / 100, seed=seed))


def attack_scale(marked: np.ndarray, factor: float) -> np.ndarray:
    from dwarf.ready_solutions.attack_solutions.geometric.scaling import Scaling

    return gray(Scaling.attack(input_image=rgb(marked), factor=factor, restore_size=True))


def attack_rotate(marked: np.ndarray, angle: float) -> np.ndarray:
    from dwarf.ready_solutions.attack_solutions.geometric.rotation import Rotation

    return Rotation.attack(input_image=rgb(marked), angle=angle, resample="bicubic", expand=False, fill=0)


def inverse_rotate(attacked_rgb: np.ndarray, angle: float) -> np.ndarray:
    from dwarf.ready_solutions.attack_solutions.geometric.rotation import Rotation

    return gray(Rotation.attack(input_image=attacked_rgb, angle=-angle, resample="bicubic", expand=False, fill=0))


def decompose(block: np.ndarray):
    low1, band1 = ct.lpdec(np.asarray(block, dtype=np.float64), H, G)
    low2, band2 = ct.lpdec(low1, H, G)
    low3, band3 = ct.lpdec(low2, H, G)
    return [low3, band3, band2, ct.dfbdec_l(band1, "pkva", 3)]


def reconstruct(parts) -> np.ndarray:
    low3, band3, band2, directions = parts
    low2 = ct.lprec(low3, band3, H, G)
    low1 = ct.lprec(low2, band2, H, G)
    return ct.lprec(low1, ct.dfbrec_l(directions, "pkva"), H, G)


def project(source: np.ndarray, marked: np.ndarray, key: dict, bits: np.ndarray, steps: int) -> np.ndarray:
    """Fixed post-synthesis selected-band correction from the accepted report."""
    corrected = np.asarray(marked, dtype=np.float64).copy()
    positions = np.flatnonzero(key["block_mask"])
    a3 = key["a3"]
    a1 = 1.3 - a3
    targets = []
    for j, position in enumerate(positions):
        top, left = divmod(int(position), 32)
        band = np.asarray(
            decompose(source[top * 16 : (top + 1) * 16, left * 16 : (left + 1) * 16])[3][int(key["directions"][j])]
        )
        factor = (
            a1 * np.exp(-0.05 * np.abs(band)) + a3
            if bits[j]
            else (-a1 / (a3 * a3)) * np.exp(-0.05 * np.abs(band)) + 1 / a3
        )
        targets.append(band * factor)
    for _ in range(steps):
        for j, position in enumerate(positions):
            top, left = divmod(int(position), 32)
            region = np.s_[top * 16 : (top + 1) * 16, left * 16 : (left + 1) * 16]
            parts = decompose(corrected[region])
            parts[3][int(key["directions"][j])] = targets[j]
            corrected[region] = reconstruct(parts)
        corrected = np.clip(np.rint(corrected), 0, 255)
    return corrected.astype(np.uint8)


def embed(name: str, repeat: int, length: int, family: int, *, projection: bool, strength: float | None = None):
    source = load_host(name)
    bits = bits_for(name, repeat, length, family)
    config = SPEC["experiment"]["embedding"]
    correction = config["projection"].get(name) if projection else None
    a3 = strength if strength is not None else correction["a3"] if correction else config["tuned_a3"][name]
    marked, key = ALGORITHM.embedding(input_image=source, watermark_bits=bits, a3=a3)
    if correction:
        marked = project(source, marked, key, bits, correction["steps"])
    return source, bits, marked, key


def extract(marked: np.ndarray, key: dict, attack: str, value: float) -> np.ndarray:
    cfg = SPEC["experiment"]["extraction"]
    options = {"input_image": marked, "side_info": key}
    if attack == "awgn":
        rule = cfg["awgn"]
        gain = np.asarray(cfg["directional_awgn_gain"])[key["directions"]]
        options.update(
            beta_cap=rule["beta_cap"],
            noise_std=rule["gain_factor"] * value * gain,
            decision_threshold=rule["threshold_per_sigma"] * value,
        )
    elif attack == "jpeg" and value <= cfg["jpeg_low_quality"]["max_quality"]:
        rule = cfg["jpeg_low_quality"]
        options.update(
            beta_cap=rule["beta_cap"], coefficient_llr_clip=rule["llr_clip"], decision_threshold=rule["threshold"]
        )
    elif attack == "salt":
        rule = cfg["salt"]
        options.update(
            beta_cap=rule["beta_cap"],
            noise_std=rule["noise_factor"] * math.sqrt(value),
            coefficient_llr_clip=rule["llr_clip"],
            decision_threshold=rule["threshold"],
        )
    elif attack == "scaling" and value <= cfg["scaling_reduction"]["max_factor"]:
        rule = cfg["scaling_reduction"]
        options.update(beta_cap=rule["beta_cap"], decision_threshold=rule["threshold_below_0_9"] if value <= 0.8 else 0)
    return ALGORITHM.extraction(**options)


def calibrated_jpeg_extract(attacked: np.ndarray, key: dict, name: str) -> np.ndarray:
    """Figure 11(b): equalize fitted JPEG subband attenuation before ML."""
    rule = SPEC["experiment"]["extraction"]["jpeg_channel"][name]
    directions = key["directions"]
    gain = np.asarray(rule["gain_by_direction"], dtype=np.float64)[directions]
    residual = np.asarray(rule["residual_by_direction"], dtype=np.float64)[directions]
    return ALGORITHM.extraction(
        input_image=attacked,
        side_info=key,
        coefficient_gain=gain,
        noise_std=rule["noise_factor"] * residual / gain,
        beta_cap=rule["beta_cap"],
        coefficient_llr_clip=rule["llr_clip"],
        decision_threshold=rule["threshold"],
    )


def comparison_awgn_extract(attacked: np.ndarray, key: dict, sigma: float) -> np.ndarray:
    """Figure 14 channel calibration for the comparison experiment."""
    rules = SPEC["experiment"]["extraction"]["comparison_awgn"]
    for rule in rules:
        if sigma <= rule["max_sigma"]:
            return ALGORITHM.extraction(
                input_image=attacked,
                side_info=key,
                beta_cap=rule["beta_cap"],
                noise_std=rule["noise_gain"] * sigma,
                decision_threshold=rule["threshold_gain"] * sigma,
                coefficient_llr_clip=rule["llr_clip"],
            )
    raise ValueError(f"No comparison AWGN detector rule for sigma={sigma}")


def profile_job(name: str, stage: str, repeat: int) -> list[dict]:
    projection = name in ("Baboon", "Map")
    source, bits, marked, key = embed(name, repeat, 128, 0, projection=projection)
    rows = []

    def add(group, x, attacked):
        rows.append(
            {
                "group": group,
                "image": name,
                "repeat": repeat,
                "x": x,
                "ber_pct": ber(
                    bits,
                    calibrated_jpeg_extract(attacked, key, name)
                    if group == "jpeg" and x <= 15
                    else extract(attacked, key, group, x),
                ),
            }
        )

    if stage in ("all", "awgn_scaling", "quality"):
        rows.append({"group": "figure9", "image": name, "repeat": repeat, "x": 0, "psnr_db": psnr(source, marked)})
    grid = SPEC["experiment"]["attack_grid"]
    if stage in ("all", "awgn_scaling", "awgn"):
        for sigma in grid["awgn_sigma"]:
            attacked = attack_awgn(marked, sigma, seed_for(name, repeat, 1, sigma // 5))
            add("awgn", sigma, attacked)
    if stage in ("all", "jpeg"):
        for quality in grid["jpeg_quality"]:
            add("jpeg", quality, attack_jpeg(marked, quality))
    if stage in ("all", "salt"):
        for index, density in enumerate(grid["salt_density_percent"]):
            add("salt", density, attack_salt(marked, density, seed_for(name, repeat, 3, index)))
    if stage in ("all", "awgn_scaling", "scaling"):
        for factor in grid["scaling_factor"]:
            add("scaling", factor, attack_scale(marked, factor))
    return rows


def capacity_job(name: str, repeat: int, length: int) -> list[dict]:
    source, bits, marked, key = embed(
        name, repeat, length, 1, projection=False, strength=SPEC["experiment"]["embedding"]["base_a3"]
    )
    rows = []
    for index, sigma in enumerate(SPEC["experiment"]["attack_grid"]["capacity_sigma"]):
        attacked = attack_awgn(marked, sigma, seed_for(name, repeat, 5 + length, index))
        recovered = ALGORITHM.extraction(input_image=attacked, side_info=key, noise_std=sigma)
        rows.append(
            {
                "group": "capacity",
                "image": name,
                "repeat": repeat,
                "x": sigma,
                "length": length,
                "ber_pct": ber(bits, recovered),
                "psnr_db": psnr(source, marked),
            }
        )
    return rows


def comparison_job(name: str, repeat: int) -> list[dict]:
    strength = SPEC["experiment"]["comparison_a3"][name]
    source, bits, marked, key = embed(name, repeat, 64, 4, projection=False, strength=strength)
    rows = [{"group": "comparison_quality", "image": name, "repeat": repeat, "x": 0, "psnr_db": psnr(source, marked)}]
    grid = SPEC["experiment"]["attack_grid"]
    if name == "Baboon":
        for quality in grid["comparison_jpeg_quality"]:
            recovered = ALGORITHM.extraction(input_image=attack_jpeg(marked, quality), side_info=key)
            rows.append(
                {"group": "tableIV", "image": name, "repeat": repeat, "x": quality, "ber_pct": ber(bits, recovered)}
            )
    for index, sigma in enumerate(grid["comparison_awgn_sigma"]):
        if sigma <= 51:
            attacked = attack_awgn(marked, sigma, seed_for(name, repeat, 40, index))
        else:
            rng = np.random.default_rng(seed_for(name, repeat, 40, index))
            attacked = np.clip(np.rint(marked.astype(float) + rng.normal(0, sigma, marked.shape)), 0, 255).astype(
                np.uint8
            )
        recovered = comparison_awgn_extract(attacked, key, sigma)
        rows.append(
            {
                "group": "figure14",
                "image": name,
                "repeat": repeat,
                "x": sigma,
                "attacked_psnr_db": psnr(source, attacked),
                "ber_pct": ber(bits, recovered),
            }
        )
    return rows


def entropy_positions(image: np.ndarray, count: int) -> np.ndarray:
    blocks = image.reshape(32, 16, 32, 16).transpose(0, 2, 1, 3).reshape(1024, 256)
    offsets = np.repeat(np.arange(1024, dtype=np.int64) * 256, 256)
    bins = np.bincount(offsets + blocks.ravel(), minlength=1024 * 256).reshape(1024, 256)
    probability = bins / 256
    logarithms = np.zeros_like(probability)
    np.log2(probability, out=logarithms, where=probability > 0)
    entropy = -np.sum(probability * logarithms, axis=1)
    return np.argsort(-entropy, kind="stable")[:count]


def coarse_curve(attacked_rgb: np.ndarray, key: dict):
    mask = key["block_mask"]
    count = int(mask.sum())
    rows = []
    for candidate in np.arange(-85, 86, 10):
        selected = entropy_positions(inverse_rotate(attacked_rgb, float(candidate)), count)
        rows.append({"angle": int(candidate), "matches": int(mask[selected].sum())})
    best = rows[int(np.argmax([row["matches"] for row in rows]))]["angle"]
    return rows, float(best)


def inverse_strength(coefficients: np.ndarray, a3: float, bit: int) -> np.ndarray:
    magnitude = np.abs(np.asarray(coefficients, dtype=np.float64).ravel())
    a1 = 1.3 - a3
    amplitude, offset = (a1, a3) if bit else (-a1 / (a3 * a3), 1 / a3)
    estimate = magnitude / (amplitude * np.exp(-0.05 * magnitude) + offset)
    for _ in range(24):
        exponent = np.exp(-0.05 * estimate)
        factor = amplitude * exponent + offset
        derivative = factor - 0.05 * amplitude * estimate * exponent
        correction = (estimate * factor - magnitude) / derivative
        estimate = np.maximum(0, estimate - correction)
        if np.max(np.abs(correction)) < 1e-11:
            break
    return estimate


def ml_sigma(magnitudes: np.ndarray, beta: float) -> float:
    nonzero = magnitudes[magnitudes > 0]
    if not nonzero.size:
        return 1e-12
    log_sigma = 0.5 * (gammaln(3 / beta) - gammaln(1 / beta))
    log_sigma += (math.log(beta / magnitudes.size) + logsumexp(beta * np.log(nonzero))) / beta
    return float(np.exp(log_sigma))


def fine_score(corrected: np.ndarray, key: dict, beta_cap: float | None = 2.0) -> dict:
    from dwarf.ready_solutions.expertise_solutions.robustness.contourlet_rotation_mse import Contourlet_Rotation_MSE

    positions = np.flatnonzero(key["block_mask"])
    beta = np.minimum(key["beta"], beta_cap) if beta_cap is not None else key["beta"]
    a3 = key["a3"]
    sigma0 = np.empty(positions.size)
    sigma1 = np.empty(positions.size)
    for j, position in enumerate(positions):
        top, left = divmod(int(position), 32)
        block = corrected[top * 16 : (top + 1) * 16, left * 16 : (left + 1) * 16]
        _, finest = ct.lpdec(block.astype(np.float64), H, G)
        band = ct.dfbdec_l(finest, "pkva", 3)[int(key["directions"][j])]
        sigma0[j] = ml_sigma(inverse_strength(band, a3, 0), float(beta[j]))
        sigma1[j] = ml_sigma(inverse_strength(band, a3, 1), float(beta[j]))
    args = {"original_sigma": key["sigma_x"], "rotated_sigma_f0": sigma0, "rotated_sigma_f1": sigma1}
    return {
        "paper_mse": Contourlet_Rotation_MSE.expertise(**args),
        "min_distance_mse": Contourlet_Rotation_MSE.expertise(**args, branch_mode="min_distance"),
    }


def blend_angle(curve: list[dict]) -> float:
    cfg = SPEC["experiment"]["extraction"]["rotation"]
    paper = np.asarray([point["paper_mse"] for point in curve])
    distance = np.asarray([point["min_distance_mse"] for point in curve])
    paper = (paper - paper.min()) / max(np.ptp(paper), 1e-12)
    distance = (distance - distance.min()) / max(np.ptp(distance), 1e-12)
    weight = cfg["paper_mse_weight"]
    return float(curve[int(np.argmin(weight * paper + (1 - weight) * distance))]["angle"])


def rotation_job(name: str, angle: float, scenario: str) -> list[dict]:
    if scenario == "tableII":
        repeat, length, family = 9, 128, 3
        # Baboon rotation deliberately retains the original, unprojected embedding.
        projection = name == "Map"
        strength = SPEC["experiment"]["embedding"]["rotation_a3"][name]
        if projection:
            strength = None
    elif scenario == "figure12":
        repeat, length, family = 0, 128, 3
        projection, strength = False, SPEC["experiment"]["embedding"]["base_a3"]
    else:
        repeat, length, family = 0, 64, 4
        projection, strength = False, SPEC["experiment"]["comparison_a3"][name]
    _, bits, marked, key = embed(name, repeat, length, family, projection=projection, strength=strength)
    attacked = attack_rotate(marked, angle)
    coarse, coarse_angle = coarse_curve(attacked, key)
    fine = []
    for candidate in np.linspace(coarse_angle - 5, coarse_angle + 5, 21):
        fine.append(
            dict(
                angle=float(candidate),
                **fine_score(
                    inverse_rotate(attacked, float(candidate)), key, beta_cap=2.0 if scenario == "tableII" else None
                ),
            )
        )
    if scenario == "tableII":
        estimate = blend_angle(fine)
        # Local correction outside the article: one neighboring fine-angle sample.
        if abs(coarse_angle) == 5 and estimate == 0:
            step = SPEC["experiment"]["extraction"]["rotation"]["boundary_extension_degrees"]
            candidate = -step if coarse_angle == 5 else step
            extra = dict(angle=float(candidate), **fine_score(inverse_rotate(attacked, candidate), key))
            estimate = blend_angle(fine + [extra])
    else:
        estimate = float(min(fine, key=lambda row: row["paper_mse"])["angle"])
    corrected = inverse_rotate(attacked, estimate)
    recovered = ALGORITHM.extraction(input_image=corrected, side_info=key, beta_cap=2)
    row = {
        "group": scenario,
        "image": name,
        "repeat": repeat,
        "x": angle,
        "ber_pct": ber(bits, recovered),
        "coarse_estimate": coarse_angle,
        "fine_estimate": estimate,
    }
    if scenario == "figure12":
        row["coarse"] = coarse
        row["fine"] = [{"angle": r["angle"], "mse": r["paper_mse"]} for r in fine]
    return [row]


def run_task(task: tuple) -> list[dict]:
    kind, *args = task
    if kind == "profile":
        return profile_job(*args)
    if kind == "capacity":
        return capacity_job(*args)
    if kind == "comparison":
        return comparison_job(*args)
    if kind == "rotation":
        return rotation_job(*args)
    raise ValueError(task)


def tasks_for(spec: dict, quick: bool) -> list[tuple]:
    windows = spec["experiment"]["repeat_windows"]
    if quick:
        return [("profile", "Baboon", "all", windows["Baboon"]["profile"][0])]
    tasks = []
    for name in IMAGES:
        window = windows[name]
        if name in ("Baboon", "Map"):
            stages = [("all", window["profile"])]
        elif name == "Barbara":
            stages = [("awgn_scaling", window["awgn_and_scaling"]), ("jpeg", window["jpeg"]), ("salt", window["salt"])]
        else:
            stages = [(stage, window[stage]) for stage in ("awgn", "jpeg", "salt", "scaling")]
            stages.append(("quality", windows["quality_nonprojected"]))
        for stage, (start, end) in stages:
            tasks.extend(("profile", name, stage, repeat) for repeat in range(start, end + 1))
    grid = spec["experiment"]["attack_grid"]
    for name in IMAGES:
        for repeat in range(windows["capacity"][0], windows["capacity"][1] + 1):
            tasks.extend(("capacity", name, repeat, length) for length in grid["capacity_lengths"])
        comparison_window = windows["comparison_baboon" if name == "Baboon" else "comparison_other"]
        tasks.extend(("comparison", name, repeat) for repeat in range(comparison_window[0], comparison_window[1] + 1))
        tasks.extend(("rotation", name, angle, "tableII") for angle in grid["rotation_degrees"])
    tasks.extend(("rotation", name, angle, "figure12") for name, angle in (("Couple", 27), ("Barbara", -31)))
    tasks.extend(
        ("rotation", "Baboon", angle, "tableV")
        for angle in spec["reference"]["tableV_rotation_64bit"]["angles_degrees"]
    )
    return tasks


def save_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                }
            )


def summarize(rows: list[dict], spec: dict) -> list[dict]:
    reference = spec["reference"]
    mapping = {
        "figure9": ("figure9_psnr_db", None, None, "psnr_db"),
        "awgn": ("figure11a_awgn_approx", "noise_sigma_levels", "ber_percent", "ber_pct"),
        "jpeg": ("figure11b_jpeg_approx", "qualities", "ber_percent", "ber_pct"),
        "salt": ("tableI_salt_pepper", "density_percent", "ber_percent", "ber_pct"),
        "scaling": ("tableIII_scaling", "factors", "ber_percent", "ber_pct"),
        "tableII": ("tableII_rotation", "angles_degrees", "ber_percent", "ber_pct"),
    }
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["group"], row["image"], row["x"], row.get("length"))].append(row)
    output = []
    for (group, name, x, length), observations in sorted(grouped.items(), key=lambda item: str(item[0])):
        field = "psnr_db" if group in ("figure9", "comparison_quality") else "ber_pct"
        if field not in observations[0]:
            continue
        measured = float(np.mean([row[field] for row in observations]))
        paper = ""
        if group in mapping:
            ref_name, x_name, y_name, _ = mapping[group]
            if group == "figure9":
                paper = reference[ref_name][name]
            else:
                entry = reference[ref_name]
                paper = entry[y_name][name][entry[x_name].index(x)]
        elif group in ("tableIV", "tableV"):
            section = reference["tableIV_jpeg_64bit" if group == "tableIV" else "tableV_rotation_64bit"]
            x_key = "qualities" if group == "tableIV" else "angles_degrees"
            paper = section["proposed_ber_percent"][section[x_key].index(x)]
        summary_row = {
            "group": group,
            "image": name,
            "x": x,
            "length": length or "",
            "measured": measured,
            "article": paper,
            "count": len(observations),
        }
        if group == "figure14":
            summary_row["attacked_psnr_db_mean"] = float(np.mean([row["attacked_psnr_db"] for row in observations]))
        output.append(summary_row)

    # Figure 10 uses the repository's published BER<1% capacity definition.
    from dwarf.ready_solutions.expertise_solutions.robustness.akhaee_capacity import Akhaee_Capacity

    capacity = {
        (row["image"], row["repeat"], row["length"], row["x"]): row["ber_pct"] / 100
        for row in rows
        if row["group"] == "capacity"
    }
    lengths = spec["experiment"]["attack_grid"]["capacity_lengths"]
    first, last = spec["experiment"]["repeat_windows"]["capacity"]
    repeats = range(first, last + 1)
    for index, sigma in enumerate(reference["figure10_capacity_approx"]["noise_sigma_levels"]):
        values = []
        for repeat in repeats:
            if capacity:
                matrix = np.asarray(
                    [[capacity[(name, repeat, length, sigma)] for length in lengths] for name in IMAGES]
                )
                values.append(Akhaee_Capacity.expertise(message_lengths=lengths, ber_values=matrix))
        if values:
            output.append(
                {
                    "group": "figure10",
                    "image": "average",
                    "x": sigma,
                    "length": "",
                    "measured": float(np.mean(values)),
                    "article": reference["figure10_capacity_approx"]["bits"][index],
                    "count": len(values),
                }
            )

    awgn = [row for row in output if row["group"] == "awgn"]
    figure13 = reference["figure13_awgn_approx"]
    for index, sigma in enumerate(figure13["noise_sigma_levels"]):
        values = [row["measured"] for row in awgn if row["x"] == sigma]
        if len(values) == len(IMAGES):
            output.append(
                {
                    "group": "figure13",
                    "image": "average",
                    "x": sigma,
                    "length": "",
                    "measured": float(np.mean(values)),
                    "article": figure13["ber_percent"][index],
                    "count": len(values),
                }
            )

    capacity_sigma = spec["experiment"]["attack_grid"]["capacity_sigma"][1]
    for length in lengths:
        values = [
            row["ber_pct"]
            for row in rows
            if row["group"] == "capacity" and row["length"] == length and row["x"] == capacity_sigma
        ]
        if values:
            output.append(
                {
                    "group": "figure15",
                    "image": "average",
                    "x": length,
                    "length": "",
                    "measured": float(np.mean(values)),
                    "article": "",
                    "count": len(values),
                }
            )

    for row in rows:
        if row["group"] != "figure12":
            continue
        for curve, field in (("coarse", "matches"), ("fine", "mse")):
            published = reference[f"figure12_{curve}_approx"][row["image"]]
            known = dict(zip(published["x"], published["y"], strict=True))
            for point in row[curve]:
                output.append(
                    {
                        "group": f"figure12_{curve}",
                        "image": row["image"],
                        "x": point["angle"],
                        "length": "",
                        "measured": point[field],
                        "article": known.get(point["angle"], ""),
                        "count": 1,
                    }
                )
    return output


def build_backend(directory: Path) -> None:
    command = [
        sys.executable,
        str(ROOT / "tests/data_embed/build_frequency_backend.py"),
        "--repo",
        str(ROOT),
        "--output-dir",
        str(directory),
        "--algorithms",
        "contourlet",
    ]
    completed = subprocess.run(command, cwd=directory.parent, capture_output=True, text=True, timeout=600)
    if completed.returncode:
        raise RuntimeError(f"Contourlet Cython build failed:\n{completed.stdout}\n{completed.stderr}")


def validate_spec(spec: dict) -> None:
    experiment = spec["experiment"]
    if spec.get("schema_version") != 1 or experiment.get("algorithm") != "Contourlet":
        raise ValueError("Expected Contourlet paper manifest schema 1")
    if tuple(experiment["outputs"]) != ("observations.csv", "summary.csv", "manifest.json"):
        raise ValueError("Unexpected paper output contract")
    if tuple(experiment["hosts"]) != IMAGES:
        raise ValueError("Expected five Akhaee host images")
    for name, host in experiment["hosts"].items():
        path = ROOT / experiment["images_dir"] / host["file"]
        if sha256(path) != host["sha256"]:
            raise ValueError(f"Host hash mismatch: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "examples/pipeline/contourlet_paper_reproduction_manifest.yaml"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--quick", action="store_true", help="One Baboon watermark for a short plumbing check")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = args.config.resolve()
    output = args.output_dir.resolve()
    spec = yaml.safe_load(config.read_text(encoding="utf-8"))
    validate_spec(spec)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "observations.partial.jsonl"
    if {path.name for path in output.iterdir()} - {checkpoint.name}:
        raise ValueError(f"Output directory already contains final or unrelated files: {output}")
    work = tasks_for(spec, args.quick)
    saved = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            task = tuple(item["task"])
            if task not in work or task in saved:
                raise ValueError(f"Invalid or duplicate checkpoint task: {task}")
            saved[task] = item["rows"]
    with tempfile.TemporaryDirectory(prefix="contourlet_paper_backend_") as temporary:
        backend = Path(temporary) / "lib"
        build_backend(backend)
        remaining = [task for task in work if task not in saved]
        print(f"Contourlet paper: {len(saved)} cached, {len(remaining)} remaining", flush=True)
        with (
            checkpoint.open("a", encoding="utf-8") as stream,
            ProcessPoolExecutor(
                max_workers=args.workers, initializer=install_backend, initargs=(backend, spec)
            ) as pool,
        ):
            futures = {pool.submit(run_task, task): task for task in remaining}
            for index, future in enumerate(as_completed(futures), 1):
                task = futures[future]
                rows = future.result()
                stream.write(json.dumps({"task": task, "rows": rows}) + "\n")
                stream.flush()
                saved[task] = rows
                if index == 1 or index % 20 == 0 or index == len(remaining):
                    print(f"Contourlet paper: {index}/{len(remaining)} {task}", flush=True)
        observations = [row for task in work for row in saved[task]]
        observations.sort(key=lambda row: (row["group"], row["image"], row["repeat"], row["x"], row.get("length", 0)))
        summary = summarize(observations, spec)
        save_csv(output / "observations.csv", observations)
        save_csv(output / "summary.csv", summary)
        source_paths = {
            "embedding_utils_pyx": "dwarf/ready_solutions/utils/embedding_utils_pyx.pyx",
            "awgn": "dwarf/ready_solutions/attack_solutions/noise/awgn.py",
            "jpeg": "dwarf/ready_solutions/attack_solutions/compression/jpeg.py",
            "salt_and_pepper": "dwarf/ready_solutions/attack_solutions/noise/salt_and_pepper.py",
            "scaling": "dwarf/ready_solutions/attack_solutions/geometric/scaling.py",
            "rotation": "dwarf/ready_solutions/attack_solutions/geometric/rotation.py",
            "rotation_mse": "dwarf/ready_solutions/expertise_solutions/robustness/contourlet_rotation_mse.py",
        }
        manifest = {
            "run_kind": "test_Contourlet",
            "config_sha256": sha256(config),
            "runner_sha256": sha256(Path(__file__)),
            "source_sha256": sha256(ROOT / spec["experiment"]["source"]),
            "helper_sha256": sha256(ROOT / "dwarf/ready_solutions/utils/embedding_utils_pyx.pyx"),
            "dependency_sha256": {name: sha256(ROOT / path) for name, path in source_paths.items()},
            "seed": spec["experiment"]["seed"],
            "repeats": spec["experiment"]["repeats"],
            "inputs": {
                name: {"file": host["file"], "sha256": host["sha256"]}
                for name, host in spec["experiment"]["hosts"].items()
            },
            "tasks": len(work),
            "observations": len(observations),
            "quick": args.quick,
            "numpy": np.__version__,
            "pillow": Image.__version__,
            "pycontourlet_file": str(Path(ct.__file__).resolve()),
            "pycontourlet_sha256": sha256(Path(ct.__file__).resolve()),
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        checkpoint.unlink()
    print(f"Wrote {output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
