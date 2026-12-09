"""Ошибка синхронизации при повороте из Akhaee et al. (2010), формулы (31)–(32)."""

import numpy as np

from dwarf.core.expertise_orchestrator.expertise_core import Ready_Robustness_Expertise


class Contourlet_Rotation_MSE(Ready_Robustness_Expertise):
    """Средний квадрат ошибки оценённых σ блоков после коррекции поворота."""

    @staticmethod
    def expertise(**args):
        """Вычисляет среднее (σ_x - min(σ_x|f0, σ_x|f1))² по блокам.

        Здесь используются стандартные отклонения контурлет-коэффициентов.
        ``branch_mode='paper'`` реализует min(σ₀, σ₁) из формулы (32).
        ``'min_distance'`` выбирает гипотезу, ближайшую к исходному σ;
        это диагностическая модификация, отсутствующая в статье.
        """
        defaults = {"original_sigma": None, "rotated_sigma_f0": None,
                    "rotated_sigma_f1": None, "branch_mode": "paper"}
        args = {**defaults, **args}
        vectors = []
        for name in ("original_sigma", "rotated_sigma_f0", "rotated_sigma_f1"):
            vector = np.asarray(args[name], dtype=np.float64)
            if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)) or np.any(vector < 0):
                raise ValueError(f"{name} must be a nonempty vector of finite nonnegative standard deviations")
            vectors.append(vector)
        original, f0, f1 = vectors
        if original.shape != f0.shape or original.shape != f1.shape:
            raise ValueError("all sigma vectors must have the same shape")
        if args["branch_mode"] == "paper":
            difference = original - np.minimum(f0, f1)
            return float(np.mean(difference * difference))
        if args["branch_mode"] == "min_distance":
            return float(np.mean(np.minimum(np.square(original - f0),
                                            np.square(original - f1))))
        raise ValueError("branch_mode must be 'paper' or 'min_distance'")
