"""Перевод матрицы изображения между цветовыми моделями и оценка потерь перевода."""

import math

import numpy as np
from PIL import Image

CHANNELS = {
    "RGB": 3,
    "L": 1,
    "YCbCr": 3,
    "HSV": 3,
    "LAB": 3,
    "CMYK": 4,
}
"""Поддерживаемые цветовые модели и число каналов каждой из них."""

MODELS = tuple(CHANNELS)
"""Имена моделей в порядке объявления — порядок строк и столбцов таблицы потерь."""

_ALIASES = {
    "GRAY": "L",
    "GREY": "L",
    "GRAYSCALE": "L",
    "YCBCR": "YCbCr",
}
"""Имена, которые принимаются наравне с каноническими."""


def _canonical(model) -> str:
    """
    Приводит имя цветовой модели к каноническому виду.

    Args:
        model (str): имя модели в любом регистре, допускаются псевдонимы
            'gray', 'grey' и 'grayscale' для модели 'L'

    Returns:
        str: имя модели в виде, который понимает Pillow

    Raises:
        TypeError: если имя не является строкой
        ValueError: если модель не поддерживается
    """
    if not isinstance(model, str):
        raise TypeError(f"color model must be a string, got {type(model).__name__}")

    name = model.strip().upper()
    name = _ALIASES.get(name, name)

    if name not in CHANNELS:
        raise ValueError(f"unsupported color model {model!r}, expected one of: {', '.join(MODELS)}")

    return name


def _to_matrix(image, model: str) -> np.ndarray:
    """
    Приводит вход к матрице целых уровней заданной цветовой модели.

    Уровни округляются и прижимаются к диапазону 0..255: как и на границах
    контракта атак, изображение всегда целочисленное.

    Матрица модели 'L' принимается в форме (H, W) и в форме (H, W, 1),
    а возвращается всегда как (H, W).

    Args:
        image (np.ndarray): матрица изображения любого числового типа
        model (str): каноническое имя цветовой модели

    Returns:
        np.ndarray: матрица типа uint8 формы (H, W) для модели 'L'
            и (H, W, CHANNELS[model]) для остальных моделей

    Raises:
        ValueError: если форма матрицы не соответствует модели
    """
    array = np.asarray(image)
    channels = CHANNELS[model]

    if channels == 1:
        if array.ndim == 3 and array.shape[2] == 1:
            array = array[..., 0]

        if array.ndim != 2:
            raise ValueError(f"expected a {model} image matrix of shape (H, W), got {array.shape}")
    elif array.ndim != 3 or array.shape[2] != channels:
        raise ValueError(f"expected a {model} image matrix of shape (H, W, {channels}), got {array.shape}")

    if model == "YCbCr":
        if array.dtype != np.float64:
            raise TypeError("YCbCr input must be np.float64")
        if not np.isfinite(array).all():
            raise ValueError("There is a non finite value in array")
        return array.copy(order="C")

    return np.clip(array, 0, 255).round().astype(np.uint8)


def _quantize_u8(values):
    return np.clip(np.floor(values + 0.5), 0, 255).astype(np.uint8)


def _rgb_to_ycbcr(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.float64), -1, 0)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return np.stack((y, (b - y) / 1.772, (r - y) / 1.402), axis=-1)


def _ycbcr_to_rgb(data):
    y, cb, cr = np.moveaxis(data, -1, 0)
    r = y + 1.402 * cr
    b = y + 1.772 * cb
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return _quantize_u8(np.stack((r, g, b), axis=-1))


def convert_color(image, source: str, target: str) -> np.ndarray:
    """
    Переводит матрицу изображения из одной цветовой модели в другую.

    Поддерживаются модели Pillow: 'RGB', 'L', 'YCbCr', 'HSV', 'LAB' и 'CMYK'.
    Имена нечувствительны к регистру. Пары, которые Pillow не переводит
    напрямую, идут через RGB.

    Все каналы всех моделей представлены целыми уровнями 0..255, поэтому
    перевод в общем случае необратим: цену перевода считают conversion_loss
    и convert_with_loss. Исключением является только YCbCr, так как он работает с float64 для большей точности.

    Результат создаётся копированием, поэтому его можно менять на месте,
    не затрагивая матрицу вызывающего кода.

    Args:
        image (np.ndarray): матрица изображения в модели source, любого
            числового типа; форма (H, W) или (H, W, 1) для модели 'L',
            (H, W, 3) для 'RGB', 'YCbCr', 'HSV' и 'LAB', (H, W, 4) для 'CMYK'
        source (str): цветовая модель входа
        target (str): цветовая модель результата

    Returns:
        np.ndarray: матрица типа uint8 в модели target; форма (H, W) для
            модели 'L' и (H, W, CHANNELS[target]) для остальных моделей

    Raises:
        TypeError: если имя модели не является строкой
        ValueError: если модель не поддерживается либо форма матрицы
            не соответствует модели source
    """
    source = _canonical(source)
    target = _canonical(target)
    data = _to_matrix(image, source)

    if source == target:
        return data

    if target == "YCbCr":
        if source == "L":
            result = np.zeros((*data.shape, 3), dtype=np.float64)
            result[..., 0] = data
            return result

        if source != "RGB":
            data = np.asarray(Image.fromarray(data, source).convert("RGB"))

        return _rgb_to_ycbcr(data)

    if source == "YCbCr":
        if target == "L":
            return _quantize_u8(data[..., 0])

        data = _ycbcr_to_rgb(data)
        if target == "RGB":
            return data

        source = "RGB"

    img = Image.fromarray(data, source)

    # В Pillow 10.0 для переходов в LAB и из LAB нужен промежуточный RGB.
    if "LAB" in (source, target) and "RGB" not in (source, target):
        img = img.convert("RGB")

    return np.array(img.convert(target))


def conversion_loss(image, source: str, target: str) -> dict:
    """
    Считает потери перевода из одной цветовой модели в другую.

    Потери измеряются обратным переводом: изображение переводится в target
    и возвращается в source, после чего результат сравнивается с исходной
    матрицей. Прямое сравнение матриц разных моделей смысла не имеет, а такой
    замер показывает именно цену перехода — квантование каналов до целых
    уровней, сведение цветов к охвату модели и безвозвратную потерю части
    информации у моделей вроде 'L'.

    Результат нулевой тогда и только тогда, когда переход обратим на этом
    изображении; на другом изображении та же пара моделей может терять больше.

    Args:
        image (np.ndarray): матрица изображения в модели source
        source (str): цветовая модель входа
        target (str): цветовая модель, цена перехода в которую измеряется

    Returns:
        dict: словарь с ключами
            'source' (str): каноническое имя модели входа
            'target' (str): каноническое имя целевой модели
            'mean_abs' (float): средняя абсолютная разница уровней
            'max_abs' (int): наибольшая абсолютная разница уровней
            'changed' (float): доля пикселей, изменившихся хотя бы по одному каналу
            'psnr' (float): PSNR в децибелах, inf при точном совпадении
            'lossless' (bool): True, если матрица совпала с исходной побитово

    Raises:
        TypeError: если имя модели не является строкой
        ValueError: если модель не поддерживается либо форма матрицы
            не соответствует модели source
    """
    source = _canonical(source)
    target = _canonical(target)
    original = _to_matrix(image, source)

    restored = convert_color(convert_color(original, source, target), target, source)
    difference = np.abs(np.subtract(restored, original, dtype=np.float64))
    mse = float(np.mean(difference**2))
    changed_pixels = difference != 0
    if changed_pixels.ndim == 3:
        changed_pixels = changed_pixels.any(axis=2)

    return {
        "source": source,
        "target": target,
        "mean_abs": float(difference.mean()),
        "max_abs": float(difference.max()),
        "changed": float(changed_pixels.mean()),
        "psnr": math.inf if mse == 0.0 else 10.0 * math.log10(255.0**2 / mse),
        "lossless": bool(np.array_equal(restored, original)),
    }


def convert_with_loss(image, source: str, target: str) -> tuple:
    """
    Переводит изображение в другую цветовую модель и сразу сообщает потери.

    Основная функция модуля: на вход матрица в одной модели, на выходе
    матрица в другой модели и рядом с ней цена перевода.

    Args:
        image (np.ndarray): матрица изображения в модели source
        source (str): цветовая модель входа
        target (str): цветовая модель результата

    Returns:
        tuple: пара (np.ndarray, dict) — матрица в модели target
            и потери перевода в том же виде, что возвращает conversion_loss

    Raises:
        TypeError: если имя модели не является строкой
        ValueError: если модель не поддерживается либо форма матрицы
            не соответствует модели source
    """
    converted = convert_color(image, source, target)
    return converted, conversion_loss(image, source, target)


def loss_table(image, source: str = "RGB", models=None) -> dict:
    """
    Строит таблицу потерь для переходов между всеми парами моделей.

    Изображение сначала переводится в модель строки, а затем измеряется цена
    перехода из неё в модель столбца. Поэтому таблица отвечает на вопрос
    «сколько стоит шаг из модели строки в модель столбца», а не «сколько
    потеряно от исходного изображения»: подготовка строки сама может быть
    необратимой, и её цена в ячейку не входит. Диагональ нулевая.

    Args:
        image (np.ndarray): матрица изображения в модели source
        source (str): цветовая модель входа (по умолчанию 'RGB')
        models (list | tuple | None): модели, которые попадут в таблицу;
            None означает все поддерживаемые модели (по умолчанию None)

    Returns:
        dict: вложенный словарь вида {модель строки: {модель столбца: потери}},
            где потери — словарь в том же виде, что возвращает conversion_loss

    Raises:
        TypeError: если имя модели не является строкой
        ValueError: если модель не поддерживается либо форма матрицы
            не соответствует модели source
    """
    source = _canonical(source)
    names = MODELS if models is None else tuple(_canonical(model) for model in models)
    table = {}

    for row in names:
        prepared = convert_color(image, source, row)
        table[row] = {column: conversion_loss(prepared, row, column) for column in names}

    return table


def format_loss_table(table: dict, metric: str = "mean_abs") -> str:
    """
    Выравнивает таблицу потерь в текст, пригодный для печати.

    Подписи столбцов и строк — имена моделей: строка означает модель, из
    которой идёт переход, столбец — модель, в которую он идёт.

    Args:
        table (dict): таблица, которую вернул loss_table
        metric (str): ключ потерь для показа, например 'mean_abs', 'max_abs',
            'changed' или 'psnr' (по умолчанию 'mean_abs')

    Returns:
        str: таблица в виде текста, строки разделены переводом строки

    Raises:
        KeyError: если в потерях нет запрошенного ключа
    """
    rows = list(table)
    columns = list(table[rows[0]]) if rows else []
    width = max((len(name) for name in rows + columns), default=0)
    width = max(width, 8)

    lines = ["from \\ to".ljust(width) + "".join(name.rjust(width + 2) for name in columns)]

    for row in rows:
        cells = []

        for column in columns:
            value = table[row][column][metric]
            cells.append(("inf" if value == math.inf else f"{value:.3f}").rjust(width + 2))

        lines.append(row.ljust(width) + "".join(cells))

    return "\n".join(lines)
