"""Блочный показатель качества Q из Akhaee et al. (2010), формулы (28)–(29)."""

from numbers import Integral, Real

import numpy as np

from dwarf.core.expertise_orchestrator.expertise_core import Ready_Imperceptibility_Expertise
from dwarf.ready_solutions.utils.expertise_utils import to_gray


class Akhaee_Q(Ready_Imperceptibility_Expertise):
    """Геометрическое среднее локального индекса Q по неперекрывающимся блокам."""

    @staticmethod
    def expertise(**args):
        """Сравнивает два изображения одинаковой формы.

        ``block_size`` обязателен: статья не задаёт его численное значение.
        ``k1=0.01``, ``k2=0.03`` и ``dynamic_range=255`` соответствуют статье.
        Отрицательное локальное Q не имеет вещественного геометрического
        среднего; в этом случае функция явно сообщает об ошибке.
        """
        defaults = {
            "original_image": None,
            "distorted_image": None,
            "block_size": None,
            "k1": 0.01,
            "k2": 0.03,
            "dynamic_range": 255.0,
        }
        args = {**defaults, **args}
        block_size = args["block_size"]
        if isinstance(block_size, (bool, np.bool_)) or not isinstance(block_size, Integral) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        block_size = int(block_size)
        constants = []
        for name in ("k1", "k2", "dynamic_range"):
            value = args[name]
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive number")
            constants.append(float(value))
        k1, k2, dynamic_range = constants

        original = to_gray(args["original_image"])
        distorted = to_gray(args["distorted_image"])
        if original.shape != distorted.shape or not original.size:
            raise ValueError("images must have the same nonempty shape")
        if not (np.all(np.isfinite(original)) and np.all(np.isfinite(distorted))):
            raise ValueError("images must contain only finite values")
        height, width = original.shape
        if height % block_size or width % block_size:
            raise ValueError("both image dimensions must be divisible by block_size")

        def blocks(image):
            return (
                image.reshape(height // block_size, block_size, width // block_size, block_size)
                .transpose(0, 2, 1, 3)
                .reshape(-1, block_size * block_size)
            )

        x = blocks(original)
        y = blocks(distorted)
        mean_x = x.mean(axis=1)
        mean_y = y.mean(axis=1)
        centered_x = x - mean_x[:, None]
        centered_y = y - mean_y[:, None]
        variance_x = np.mean(centered_x * centered_x, axis=1)
        variance_y = np.mean(centered_y * centered_y, axis=1)
        covariance = np.mean(centered_x * centered_y, axis=1)
        c1 = (k1 * dynamic_range) ** 2
        c2 = (k2 * dynamic_range) ** 2
        local_q = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / (
            (mean_x**2 + mean_y**2 + c1) * (variance_x + variance_y + c2)
        )
        if np.any(local_q < 0):
            raise ValueError("geometric mean of negative local Q values is not real")
        if np.any(local_q == 0):
            return 0.0
        return float(np.exp(np.mean(np.log(local_q))))
