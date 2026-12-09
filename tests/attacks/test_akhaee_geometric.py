"""Проверки геометрических атак из экспериментов Akhaee et al."""

import numpy as np
import pytest

from dwarf.ready_solutions.attack_solutions.geometric.rotation import Rotation
from dwarf.ready_solutions.attack_solutions.geometric.scaling import Scaling


def test_rotation_90_degrees_has_the_expected_orientation():
    levels = np.arange(9, dtype=np.uint8).reshape(3, 3)
    image = np.repeat(levels[..., None], 3, axis=2)
    before = image.copy()

    result = Rotation.attack(input_image=image, angle=90, resample="nearest")

    assert np.array_equal(result, np.rot90(image))
    assert np.array_equal(image, before)


def test_rotation_can_expand_canvas():
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    rotated = Rotation.attack(input_image=image, angle=45, expand=True)
    assert rotated.shape[0] > image.shape[0]
    assert rotated.shape[1] > image.shape[1]


@pytest.mark.parametrize("angle", [float("nan"), float("inf"), True])
def test_rotation_rejects_invalid_angle(angle):
    with pytest.raises(ValueError, match="angle"):
        Rotation.attack(input_image=np.zeros((3, 3, 3), dtype=np.uint8), angle=angle)


def test_scaling_returns_to_original_dimensions_for_extraction():
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    before = image.copy()

    restored = Scaling.attack(input_image=image, factor=0.5)
    raw = Scaling.attack(input_image=image, factor=0.5, restore_size=False)

    assert restored.shape == image.shape
    assert raw.shape == (2, 3, 3)
    assert np.array_equal(image, before)
    assert np.array_equal(Scaling.attack(input_image=image, factor=1.0), image)


@pytest.mark.parametrize("factor", [0, -0.5, float("nan"), float("inf"), True])
def test_scaling_rejects_invalid_factor(factor):
    with pytest.raises(ValueError, match="factor"):
        Scaling.attack(input_image=np.zeros((3, 3, 3), dtype=np.uint8), factor=factor)
