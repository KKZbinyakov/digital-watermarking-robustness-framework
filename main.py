"""Command-line entry point for validating and running DWARF experiments."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from pydantic import ValidationError

from dwarf.core.dwarf_exceptions import Dwarf_Exception
from dwarf.pipeline_core.case_builder import Case_Builder
from dwarf.pipeline_core.config_loader import load_experiment_config
from dwarf.pipeline_core.pipeline import Parent


def run_contourlet_demo(output_dir: Path) -> int:
    """Embed and semi-blindly extract 128 bits from Asuka.jpg without attacks."""
    from dwarf.ready_solutions.embedding_solutions.frequency.contourlet import Contourlet

    source_path = Path(__file__).parent / "Asuka.jpg"
    with Image.open(source_path) as source_image:
        source = np.asarray(ImageOps.fit(source_image.convert("L"), (512, 512)), dtype=np.uint8)
    bits = np.random.default_rng(2010).integers(0, 2, size=128, dtype=np.uint8)
    embedding_result = Contourlet.embedding(input_image=source, watermark_bits=bits, a3=1.6, return_details=True)
    marked = embedding_result["embedded_image"]
    side_info = embedding_result["side_info"]
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(source).save(output_dir / "Asuka_grayscale.png")
    Image.fromarray(marked).save(output_dir / "Asuka_contourlet.png")
    np.savez(output_dir / "side_info.npz", **side_info)
    with Image.open(output_dir / "Asuka_contourlet.png") as stego_image:
        received = np.asarray(stego_image.convert("L"), dtype=np.uint8)
    with np.load(output_dir / "side_info.npz", allow_pickle=False) as archive:
        received_key = {
            "method": str(archive["method"].item()),
            "image_shape": tuple(int(value) for value in archive["image_shape"]),
            "block_size": int(archive["block_size"]),
            "block_mask": archive["block_mask"].copy(),
            "beta": archive["beta"].copy(),
            "sigma_x": archive["sigma_x"].copy(),
            "directions": archive["directions"].copy(),
            "a3": float(archive["a3"]),
        }
    recovered = Contourlet.extraction(input_image=received, side_info=received_key, num_bits=bits.size)
    signature = bits.reshape(8, 16)
    extracted = recovered.reshape(8, 16)
    Image.fromarray(signature * 255).resize((256, 128), Image.Resampling.NEAREST).save(output_dir / "watermark.png")
    Image.fromarray(extracted.astype(np.uint8) * 255).resize((256, 128), Image.Resampling.NEAREST).save(
        output_dir / "extracted_watermark.png"
    )

    mse = float(np.mean((source.astype(np.float64) - received.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)
    ber = float(np.mean(bits != recovered))
    print(f"Akhaee 2010 semi-blind Contourlet: PSNR={psnr:.2f} dB, BER={ber:.4f}")
    print(f"Images saved in {output_dir.resolve()}")
    return 0


def _current_case_counts(config, database: Path) -> dict[str, int]:
    """Count expected cases in this manifest, excluding unrelated database history."""
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        connection.execute("CREATE TEMP TABLE selected_cases (case_id TEXT PRIMARY KEY) WITHOUT ROWID")
        builder = Case_Builder(config)
        with (config.output.directory / "manifest.json").open(encoding="utf-8") as manifest:
            for line in manifest:
                entry = json.loads(line)
                # Case IDs depend on the image ID and configuration, not pixels or IPC allocation.
                builder.init_case(
                    {"image_id": entry["image_id"], "shm_name": "status-check", "shape": (1, 1, 3), "dtype": "uint8"}
                )
                connection.executemany(
                    "INSERT INTO selected_cases VALUES (?)",
                    ((case.case_id,) for case in builder.build_cases()),
                )
        return dict(
            connection.execute(
                "SELECT COALESCE(c.status, 'missing'), COUNT(*) FROM selected_cases s "
                "LEFT JOIN cases c ON c.case_id = s.case_id GROUP BY COALESCE(c.status, 'missing')"
            )
        )


def main(argv: list[str] | None = None) -> int:
    """Validate the requested configuration and return a process exit status."""
    parser = argparse.ArgumentParser(description="Validate or run a DWARF experiment.")
    parser.add_argument(
        "--contourlet-demo",
        action="store_true",
        help="run the Akhaee 2010 semi-blind example on Asuka.jpg without attacks",
    )
    parser.add_argument(
        "--demo-output",
        type=Path,
        default=Path(__file__).parent / "runs_contourlet",
        help="directory for the Contourlet demo images",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=Path(__file__).parent / "examples" / "pipeline" / "dct_jpeg.yaml",
        help="experiment YAML path (default: examples/pipeline/dct_jpeg.yaml)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="check YAML syntax and configuration schema without running an experiment",
    )
    arguments = parser.parse_args(argv)
    if arguments.contourlet_demo:
        return run_contourlet_demo(arguments.demo_output)
    try:
        config = load_experiment_config(arguments.config)
    except (Dwarf_Exception, ValidationError, OSError) as error:
        parser.error(str(error))

    if arguments.validate_only:
        print("Configuration syntax and schema are valid.")
        return 0

    if config.execution.backend != "process":
        parser.error("the current executor only supports backend='process'; serial is not implemented")
    start_method = config.execution.start_method
    if start_method == "auto":
        start_method = "spawn"
    if start_method not in multiprocessing.get_all_start_methods():
        parser.error(f"start_method={start_method!r} is unavailable on this platform")

    try:
        pipeline = Parent(config)
        pipeline.run()
        database = config.output.directory / config.output.database_filename
        counts = _current_case_counts(config, database)
        completed = counts.get("done", 0)
        incomplete = sum(count for status, count in counts.items() if status != "done")
        if incomplete or pipeline.unsaved_results_count or not completed:
            print(
                f"Pipeline failed: {completed} completed, {incomplete} incomplete, "
                f"{pipeline.unsaved_results_count} unsaved cases. Results: {database}",
                file=sys.stderr,
            )
            return 1
        print(f"Completed {completed} cases. Results: {database}")
        return 0
    except Exception as error:
        print(f"Pipeline failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
