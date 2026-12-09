"""Геометрическая атака поворотом изображения."""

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
}


def _fill_color(fill):
    """Проверяет цвет области, открытой поворотом."""
    if isinstance(fill, Real) and not isinstance(fill, (bool, np.bool_)):
        levels = np.repeat(float(fill), 3)
    else:
        try:
            levels = np.asarray(fill, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("fill must be a level or an RGB triple in 0..255") from None
    if levels.shape != (3,) or not np.all(np.isfinite(levels)) or np.any((levels < 0) | (levels > 255)):
        raise ValueError("fill must be a level or an RGB triple in 0..255")
    return tuple(np.rint(levels).astype(np.uint8).tolist())


class Rotation(Ready_Geometric_Attacks):
    """Поворачивает кадр против часовой стрелки на заданный угол в градусах."""

    @staticmethod
    def attack(**args):
        """Возвращает RGB uint8 после поворота.

        Args:
            input_image: RGB-матрица формы (H, W, 3).
            angle: угол в градусах; положительный угол вращает против часовой стрелки.
            expand: расширить холст до всего повернутого кадра; по умолчанию
                False, чтобы результат подходил пайплайну с исходным размером.
            resample: nearest, bilinear или bicubic.
            fill: уровень серого либо тройка RGB для открывшихся областей.
        """
        defaults = {"input_image": None, "angle": 5.0, "expand": False, "resample": "bicubic", "fill": 0}
        args = {**defaults, **args}
        angle = args["angle"]
        if isinstance(angle, (bool, np.bool_)) or not isinstance(angle, Real) or not math.isfinite(float(angle)):
            raise ValueError("angle must be a finite number of degrees")
        if not isinstance(args["expand"], (bool, np.bool_)):
            raise ValueError("expand must be boolean")
        resample = args["resample"]
        if resample not in _RESAMPLING:
            raise ValueError(f"unknown resample={resample!r}; expected one of {', '.join(_RESAMPLING)}")
        fill = _fill_color(args["fill"])
        source = Image.fromarray(to_matrix(args["input_image"]), "RGB")
        rotated = source.rotate(
            float(angle), resample=_RESAMPLING[resample], expand=bool(args["expand"]), fillcolor=fill
        )
        return to_array(rotated)
