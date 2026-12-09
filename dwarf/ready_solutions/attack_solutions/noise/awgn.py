"""Атака аддитивным белым гауссовым шумом (AWGN) — добавляет гауссов шум к каждому пикселю."""

import numpy as np

from dwarf.core.attack_orchestrator.attack_core import Ready_Noise_Attacks
from dwarf.ready_solutions.utils.attack_utils import to_matrix


class AWGN(Ready_Noise_Attacks):
    """
    Атака аддитивным белым гауссовым шумом (AWGN).

    Добавляет к каждому пикселю независимый гауссов шум с нулевым средним,
    моделируя шум датчика или канала передачи.
    """

    @staticmethod
    def attack(**args):
        """
        Добавляет гауссов шум к изображению.

        Args:
            args (dict): параметры атаки
                input_image (np.ndarray): матрица изображения
                sigma (float): стандартное отклонение шума в долях канала 0..1, диапазон [0.001, 0.2] (по умолчанию 0.01)
                seed (int): зерно генератора случайных чисел (по умолчанию None)
                grayscale_first_channel (bool): для RGB-копии полутонового изображения
                    повторить первый зашумлённый канал в трёх каналах (по умолчанию False)

        Returns:
            np.ndarray: матрица изображения после атаки

        Raises:
            ValueError: если sigma вне диапазона [0.001, 0.2] или включён режим
                grayscale_first_channel для неодинаковых каналов
        """
        defaults = {"input_image": None, "sigma": 0.01, "seed": None, "grayscale_first_channel": False}
        args = {**defaults, **args}
        input_image = args["input_image"]
        sigma = float(args["sigma"])
        seed = args["seed"]
        grayscale_first_channel = args["grayscale_first_channel"]

        if not isinstance(grayscale_first_channel, (bool, np.bool_)):
            raise TypeError("grayscale_first_channel must be bool")

        if not 0.001 <= sigma <= 0.2:
            raise ValueError(f"sigma must be in the range [0.001, 0.2], got {sigma}")

        rng = np.random.default_rng(seed)
        source = to_matrix(input_image)
        if grayscale_first_channel and not np.all(source == source[..., :1]):
            raise ValueError("grayscale_first_channel requires identical RGB channels")
        data = source.astype(np.float32) / 255.0

        noise = rng.normal(0, sigma, data.shape)
        noisy = np.clip(data + noise, 0, 1) * 255.0
        result = to_matrix(noisy)
        if grayscale_first_channel:
            return np.repeat(result[..., :1], 3, axis=2)
        return result
