"""Робастная ёмкость из Akhaee et al. (2010), эксперимент на рис. 10."""

from numbers import Real

import numpy as np

from dwarf.core.expertise_orchestrator.expertise_core import Ready_Robustness_Expertise


class Akhaee_Capacity(Ready_Robustness_Expertise):
    """Средняя по изображениям максимальная длина сообщения при BER < порога."""

    @staticmethod
    def expertise(**args):
        """Возвращает ёмкость в битах по измеренной матрице BER.

        ``message_lengths`` — возрастающие длины сообщений; ``ber_values`` —
        строки для разных изображений, столбцы для этих длин. Одномерный BER
        трактуется как одно изображение. Если при всех длинах BER >= порога,
        ёмкость данного изображения равна нулю.
        """
        defaults = {"message_lengths": None, "ber_values": None, "ber_threshold": 0.01}
        args = {**defaults, **args}
        lengths = np.asarray(args["message_lengths"], dtype=np.float64)
        if lengths.ndim != 1 or lengths.size == 0 or not np.all(np.isfinite(lengths)):
            raise ValueError("message_lengths must be a nonempty one-dimensional array")
        if np.any(lengths <= 0) or np.any(lengths != np.floor(lengths)) or np.any(np.diff(lengths) <= 0):
            raise ValueError("message_lengths must contain strictly increasing positive integers")
        ber = np.asarray(args["ber_values"], dtype=np.float64)
        if ber.ndim == 1:
            ber = ber[None, :]
        if ber.ndim != 2 or ber.shape[0] == 0 or ber.shape[1] != lengths.size:
            raise ValueError("ber_values must have shape (images, message_lengths)")
        if not np.all(np.isfinite(ber)) or np.any((ber < 0) | (ber > 1)):
            raise ValueError("BER values must be finite and in [0, 1]")
        threshold = args["ber_threshold"]
        if (
            isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, Real)
            or not np.isfinite(threshold)
            or not 0 < threshold <= 1
        ):
            raise ValueError("ber_threshold must be in (0, 1]")
        per_image_capacity = np.max(np.where(ber < threshold, lengths[None, :], 0), axis=1)
        return float(np.mean(per_image_capacity))
