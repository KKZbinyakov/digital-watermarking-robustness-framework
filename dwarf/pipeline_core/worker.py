import importlib
from hashlib import sha256
from multiprocessing import shared_memory

import numpy as np

from dwarf.core.attack_orchestrator.attack_core import Attack_Core
from dwarf.core.dwarf_exceptions import Dwarf_Exception
from dwarf.core.embedding_orchestrator.embedding_core import Embedding_Core
from dwarf.core.expertise_orchestrator.expertise_core import Expertise_Core
from dwarf.core.logs.logger import logger
from dwarf.pipeline_core.case_builder import Case
from dwarf.pipeline_core.color_utils import convert_color

_WORKER_STATE = {}

METRIC_IMAGE_ARTIFACTS = frozenset(
    {
        "original_image",
        "embedded_image",
        "attacked_image",
    }
)


def init_worker(plugin_paths, watermark_spec, experiment_seed, output_spec, output_directory, base_color_mode):
    for path in plugin_paths:
        importlib.import_module(path)

    _WORKER_STATE["watermark_spec"] = watermark_spec
    _WORKER_STATE["experiment_seed"] = experiment_seed
    _WORKER_STATE["output_spec"] = output_spec
    _WORKER_STATE["output_directory"] = output_directory
    _WORKER_STATE["base_color_mode"] = base_color_mode


def bind_inputs(bindings, runtime, *, base_color_mode, color_mode):
    out = {}

    for name, artifact in bindings.items():
        value = runtime[artifact]

        if artifact in METRIC_IMAGE_ARTIFACTS and color_mode is not None:
            value = convert_color(value, base_color_mode, color_mode)

        out[name] = value

    return out


def generate_watermark(spec: dict, base_seed: int, case_seed: int, image_id: str) -> np.ndarray:
    """Детерминированно порождает ЦВЗ для одного кейса.

    spec — model_dump() от RandomBitsWatermarkSpec или FixedBitsWatermarkSpec.
    Возвращает np.ndarray формы (length,) из 0/1, dtype=uint8.
    """
    if spec["type"] == "fixed_bits":
        bits_str = spec["bits"]
        return np.frombuffer(bits_str.encode("ascii"), dtype=np.uint8) - ord("0")

    # type == "random_bits"
    scope = spec["scope"]
    if scope == "fixed_for_run":
        seed_value = base_seed
    elif scope == "per_image":
        seed_value = int.from_bytes(
            sha256(f"{base_seed}:{image_id}".encode()).digest()[:8],
            "big",
        )
    elif scope == "per_case":
        seed_value = case_seed
    else:
        raise Dwarf_Exception(f"unknown watermark scope: {scope!r}")

    length = spec["length"]
    rng = np.random.default_rng(seed_value)
    return rng.integers(0, 2, size=length, dtype=np.uint8)


def run_metrics(checkpoint, metrics, runtime, result):
    for metric in metrics:
        if metric.checkpoint == checkpoint:
            bound_inputs = bind_inputs(
                metric.inputs,
                runtime,
                base_color_mode=_WORKER_STATE["base_color_mode"],
                color_mode=metric.color_mode,
            )
            result["metrics"][metric.id] = Expertise_Core.get_expertise_class_by_name(metric.name).expertise(
                **bound_inputs, **metric.params
            )
    return result


def run_operation(
    operation,
    operation_class,
    runtime,
    params,
    *,
    base_color_mode,
    color_mode=None,
    emb_args=None,
):
    kwargs = dict(params)
    if operation == "extraction" and emb_args is not None:
        kwargs.update(emb_args)
    kwargs.update(runtime)

    stage_mode = color_mode or base_color_mode
    translate = stage_mode != base_color_mode

    if translate:
        kwargs["input_image"] = convert_color(runtime["input_image"], base_color_mode, stage_mode)

    extra = {}

    match operation:
        case "embedding":
            value = operation_class.embedding(**kwargs)

            if isinstance(value, dict):
                key = "embedded_image"

                # # Старые реализации DFT и DWT возвращают картинку под ключом "image".
                # if key not in value and operation_class.__name__ in ("DFT", "DWT"):
                #     key = "image"

                if key not in value:
                    raise Dwarf_Exception("embedding result must contain 'embedded_image'")

                extra = value.copy()
                value = extra.pop(key)

        case "attack":
            value = operation_class.attack(**kwargs)

            # При return_stats=True эти атаки возвращают тройку.
            if isinstance(value, tuple) and operation_class.__name__ in ("Jpeg", "Jpeg2000"):
                value, bpp, file_bytes = value
                extra = {"bpp": bpp, "file_bytes": file_bytes}

        case "extraction":
            value = operation_class.extraction(**kwargs)

            # При return_details=True DFT и DWT возвращают словарь с битами.
            if isinstance(value, dict):
                value = value["bits"]

        case _:
            raise Dwarf_Exception(f"unknown pipeline operation: {operation}")

    if value is None:
        raise Dwarf_Exception(f"{operation} returned None")

    if translate and operation != "extraction":
        value = convert_color(value, stage_mode, base_color_mode)

    return value, extra


def run_case(case: Case) -> dict:
    global _WORKER_STATE
    result = {
        "case_id": case.case_id,
        "status": "done",
        "metrics": {},
        "artifacts": {},
        "error": None,
    }
    shm = None
    try:
        shm = shared_memory.SharedMemory(name=case.shm_name)
        image = np.ndarray(shape=case.image_shape, dtype=case.image_dtype, buffer=shm.buf)
        image.flags.writeable = False
        watermark = generate_watermark(
            spec=_WORKER_STATE["watermark_spec"],
            base_seed=_WORKER_STATE["experiment_seed"],
            case_seed=case.seed,
            image_id=case.image_id,
        )

        runtime = {
            "input_image": image,
            "original_image": image,
            "watermark": watermark,
            "original_watermark": watermark,
            "watermark_bits": watermark,
            "original_bits": watermark,
            "num_bits": len(watermark),
            "embedded_image": None,
            "attacked_image": None,
            "distorted_image": None,
            "output_image": None,
            "extracted_watermark": None,
            "extracted_bits": None,
        }

        base_mode = _WORKER_STATE["base_color_mode"]
        emb_args = []

        # Встраивание
        emb_cls = Embedding_Core.get_embedding_class_by_name(case.embedding_name)

        embedded, extra = run_operation(
            "embedding",
            emb_cls,
            runtime,
            case.embedding_params,
            base_color_mode=base_mode,
            color_mode=case.embedding_color_mode,
        )

        emb_args.append(extra)
        runtime["embedded_image"] = embedded
        runtime["input_image"] = embedded

        result = run_metrics("after_embedding", case.metrics, runtime, result)

        # Атаки
        for step in case.attack_chain:
            atk_cls = Attack_Core.get_attack_class_by_name(step.name)

            attacked, _ = run_operation(
                "attack",
                atk_cls,
                runtime,
                step.params,
                base_color_mode=base_mode,
                color_mode=step.color_mode,
            )

            runtime["attacked_image"] = attacked
            runtime["input_image"] = attacked

        if not case.attack_chain:
            runtime["attacked_image"] = embedded

        result = run_metrics("after_attack", case.metrics, runtime, result)

        # Извлечение
        extracted, _ = run_operation(
            "extraction",
            emb_cls,
            runtime,
            case.extraction_params,
            base_color_mode=base_mode,
            color_mode=case.extraction_color_mode,
            emb_args=emb_args[0],
        )

        runtime["extracted_watermark"] = extracted
        result = run_metrics("after_extraction", case.metrics, runtime, result)
        result["status"] = "done"

    except Exception as e:
        result["status"] = "failed"
        result["error"] = str(e)
    finally:
        shm.close()

    logger.log(f"case {case.case_id}: status={result['status']}, error={result['error']}, metrics={result['metrics']}")

    return result
