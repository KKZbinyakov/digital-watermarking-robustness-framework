"""Проверки трёх метрик из экспериментов Akhaee et al."""

import numpy as np
import pytest

from dwarf.ready_solutions.expertise_solutions.imperceptibility.akhaee_q import Akhaee_Q
from dwarf.ready_solutions.expertise_solutions.robustness.akhaee_capacity import Akhaee_Capacity
from dwarf.ready_solutions.expertise_solutions.robustness.contourlet_rotation_mse import Contourlet_Rotation_MSE


def test_akhaee_q_is_one_for_identical_images():
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert Akhaee_Q.expertise(original_image=image, distorted_image=image, block_size=2) == pytest.approx(1.0)


def test_akhaee_q_uses_geometric_mean_of_nonoverlapping_blocks():
    original = np.full((4, 4), 150, dtype=np.uint8)
    original[:2, :] = 100
    distorted = original.copy()
    distorted[:2, :] = 120
    c1 = (0.01 * 255) ** 2
    changed_block_q = (2 * 100 * 120 + c1) / (100**2 + 120**2 + c1)

    actual = Akhaee_Q.expertise(original_image=original, distorted_image=distorted, block_size=2)

    assert actual == pytest.approx(np.sqrt(changed_block_q))


def test_akhaee_q_rejects_undefined_real_geometric_mean():
    original = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    distorted = 255 - original
    with pytest.raises(ValueError, match="negative local Q"):
        Akhaee_Q.expertise(original_image=original, distorted_image=distorted, block_size=2)


def test_akhaee_q_requires_explicit_block_size_and_full_blocks():
    image = np.zeros((3, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="block_size"):
        Akhaee_Q.expertise(original_image=image, distorted_image=image)
    with pytest.raises(ValueError, match="divisible"):
        Akhaee_Q.expertise(original_image=image, distorted_image=image, block_size=2)


def test_robust_capacity_averages_maximum_eligible_length_per_image():
    result = Akhaee_Capacity.expertise(
        message_lengths=[32, 64, 128],
        ber_values=[[0.0, 0.005, 0.01], [0.02, 0.02, 0.02]],
    )
    assert result == 32.0


def test_robust_capacity_rejects_invalid_measurement_shape():
    with pytest.raises(ValueError, match="shape"):
        Akhaee_Capacity.expertise(message_lengths=[32, 64], ber_values=[0.0])


def test_contourlet_rotation_mse_selects_lower_branch_per_block():
    result = Contourlet_Rotation_MSE.expertise(original_sigma=[2, 4], rotated_sigma_f0=[1, 8], rotated_sigma_f1=[3, 3])
    assert result == 1.0


def test_contourlet_rotation_mse_can_select_branch_closest_to_key():
    kwargs = {"original_sigma": [5], "rotated_sigma_f0": [1], "rotated_sigma_f1": [6]}
    assert Contourlet_Rotation_MSE.expertise(**kwargs) == 16.0
    assert Contourlet_Rotation_MSE.expertise(**kwargs, branch_mode="min_distance") == 1.0


def test_contourlet_rotation_mse_rejects_misaligned_blocks():
    with pytest.raises(ValueError, match="same shape"):
        Contourlet_Rotation_MSE.expertise(original_sigma=[2, 4], rotated_sigma_f0=[1], rotated_sigma_f1=[3, 3])
