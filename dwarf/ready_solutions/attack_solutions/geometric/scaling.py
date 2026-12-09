"""Геометрическая атака масштабированием изображения."""

import math
from numbers import Real

import numpy as np
from PIL import Image

from dwarf.core.attack_orchestrator.attack_core import Ready_Geometric_Attacks
from dwarf.ready_solutions.utils.attack_utils import to_array, to_matrix

_RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


class Scaling(Ready_Geometric_Attacks):
    """Масштабирует кадр и, по умолчанию, возвращает его к исходному размеру."""

    @staticmethod
    def attack(**args):
        """Выполняет масштабирование из эксперимента Akhaee et al., табл. III.

        Детектор статьи знает исходный размер и перед извлечением возвращает
        изображение к нему. По умолчанию оба шага объединены в атаку, так как
        текущий пайплайн передает извлечению только готовую RGB-матрицу.

        Args:
            input_image: RGB-матрица формы (H, W, 3).
            factor: множитель размера по обеим осям, положительное конечное число.
            restore_size: вернуть исходные H и W после масштабирования; если
                False, вернуть непосредственно уменьшенный или увеличенный кадр.
            resample: nearest, bilinear, bicubic или lanczos для обоих шагов.
        """
        defaults = {"input_image": None, "factor": 0.75, "restore_size": True, "resample": "bicubic"}
        args = {**defaults, **args}
        factor = args["factor"]
        if isinstance(factor, (bool, np.bool_)) or not isinstance(factor, Real) or not math.isfinite(float(factor)):
            raise ValueError("factor must be a finite positive number")
        factor = float(factor)
        if factor <= 0:
            raise ValueError("factor must be a finite positive number")
        if not isinstance(args["restore_size"], (bool, np.bool_)):
            raise ValueError("restore_size must be boolean")
        resample = args["resample"]
        if resample not in _RESAMPLING:
            raise ValueError(f"unknown resample={resample!r}; expected one of {', '.join(_RESAMPLING)}")

        source = Image.fromarray(to_matrix(args["input_image"]), "RGB")
        width, height = source.size
        scaled_size = (max(1, round(width * factor)), max(1, round(height * factor)))
        scaled = source.resize(scaled_size, _RESAMPLING[resample])
        if args["restore_size"]:
            scaled = scaled.resize((width, height), _RESAMPLING[resample])
        return to_array(scaled)
