import operator as dwt_operator
import hashlib
import hmac
from functools import lru_cache
from libc.math cimport cos, sqrt, fabs, floor, ceil, log10, log, exp, ldexp, isfinite
from libc.stdint cimport uint64_t
from cpython.exc cimport PyErr_CheckSignals
import numpy as np
cimport numpy as cnp
cimport cython
cnp.import_array()


cdef double _C_DCT[8][8]
cdef bint _C_DCT_INITIALIZED = False


cdef cnp.ndarray validate_ycbcr_image(object image):
    """
    Проверяет структуру YCbCr-массива без преобразования его каналов.

    Args:
        image: массив float64 формы (H, W, 3) с конечными значениями Y, Cb, Cr;
            высота и ширина должны быть не меньше 8 для обработки блоками DCT.

    Returns:
        np.ndarray: непрерывный C-массив с исходными значениями каналов.
    """
    if image is None:
        raise ValueError("input_image is required")
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"input_image must have shape (H, W, 3) in Y, Cb, Cr order, got {arr.shape}")
    if arr.dtype != np.float64:
        raise TypeError(f"input_image must be YCbCr with dtype float64, got {arr.dtype}")
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError("input_image must contain at least one complete 8x8 block")
    if not np.all(np.isfinite(arr)):
        raise ValueError("input_image must contain only finite YCbCr values")
    return np.ascontiguousarray(arr)


cdef void init_dct_matrix():
    """
    Инициализирует ортонормированную матрицу DCT размером 8x8.
    """
    global _C_DCT_INITIALIZED
    cdef int k, n
    cdef double scale
    cdef double pi = 3.1415926535897932384626433832795

    if _C_DCT_INITIALIZED:
        return
    for k in range(8):
        scale = sqrt(1.0 / 8.0) if k == 0 else sqrt(2.0 / 8.0)
        for n in range(8):
            _C_DCT[k][n] = scale * cos(pi * (2.0 * n + 1.0) * k / 16.0)
    _C_DCT_INITIALIZED = True


cdef void apply_dct_8x8(const double block_img[8][8], double block_dct[8][8]) noexcept nogil:
    """
    Выполняет двумерное DCT блока 8x8.

    Args:
        block_img: входной пространственный блок double размером 8x8.
        block_dct: выходной буфер double размером 8x8; матрица DCT должна быть заранее инициализирована.
    """
    cdef DBlock temp
    cdef int i, j, k
    cdef double value

    for i in range(8):
        for j in range(8):
            value = 0.0
            for k in range(8):
                value += _C_DCT[i][k] * block_img[k][j]
            temp[i][j] = value
    for i in range(8):
        for j in range(8):
            value = 0.0
            for k in range(8):
                value += temp[i][k] * _C_DCT[j][k]
            block_dct[i][j] = value


cdef void apply_idct_8x8(const double block_dct[8][8], double block_img[8][8]) noexcept nogil:
    """
    Выполняет обратное двумерное DCT блока 8x8.

    Args:
        block_dct: входной блок коэффициентов double размером 8x8.
        block_img: выходной буфер double размером 8x8; матрица DCT должна быть заранее инициализирована.
    """
    cdef DBlock temp
    cdef int i, j, k
    cdef double value

    for i in range(8):
        for j in range(8):
            value = 0.0
            for k in range(8):
                value += _C_DCT[k][i] * block_dct[k][j]
            temp[i][j] = value
    for i in range(8):
        for j in range(8):
            value = 0.0
            for k in range(8):
                value += temp[i][k] * _C_DCT[k][j]
            block_img[i][j] = value


cdef void apply_haar_dwt(double[:, ::1] coeffs, double[:, ::1] scratch, int levels) noexcept nogil:
    """
    Выполняет ортонормированное Haar DWT с рекурсией только по LL.

    Args:
        coeffs: изменяемая матрица; размеры делятся на 2**levels.
        scratch: отдельный рабочий буфер той же формы, не пересекающийся с coeffs.
        levels: число уровней; вызывающий код проверяет размеры и конечность.

    Квадранты: LL сверху слева, LH сверху справа, HL снизу слева, HH снизу справа.
    LH = (a-b+c-d)/2, HL = (a+b-c-d)/2; дополнения границ нет.
    """
    cdef Py_ssize_t height = coeffs.shape[0]
    cdef Py_ssize_t width = coeffs.shape[1]
    cdef Py_ssize_t half_h, half_w, r, c
    cdef int level
    cdef double a, b, x, d

    for level in range(levels):
        half_h, half_w = height // 2, width // 2
        for r in range(half_h):
            for c in range(half_w):
                a = coeffs[2 * r, 2 * c]
                b = coeffs[2 * r, 2 * c + 1]
                x = coeffs[2 * r + 1, 2 * c]
                d = coeffs[2 * r + 1, 2 * c + 1]
                scratch[r, c] = (a + b + x + d) / 2.0
                scratch[r, c + half_w] = (a - b + x - d) / 2.0
                scratch[r + half_h, c] = (a + b - x - d) / 2.0
                scratch[r + half_h, c + half_w] = (a - b - x + d) / 2.0
        for r in range(height):
            for c in range(width):
                coeffs[r, c] = scratch[r, c]
        height, width = half_h, half_w


cdef void apply_haar_idwt(double[:, ::1] coeffs, double[:, ::1] scratch, int levels) noexcept nogil:
    """
    Восстанавливает пространственную матрицу после apply_haar_dwt.

    Args:
        coeffs: изменяемая матрица коэффициентов с расположением LL, LH, HL, HH.
        scratch: отдельный рабочий буфер той же формы, не пересекающийся с coeffs.
        levels: число уровней прямого преобразования; размеры делятся на 2**levels.
    """
    cdef Py_ssize_t height = coeffs.shape[0] >> (levels - 1)
    cdef Py_ssize_t width = coeffs.shape[1] >> (levels - 1)
    cdef Py_ssize_t half_h, half_w, r, c
    cdef int level
    cdef double ll, lh, hl, hh

    for level in range(levels):
        half_h, half_w = height // 2, width // 2
        for r in range(half_h):
            for c in range(half_w):
                ll = coeffs[r, c]
                lh = coeffs[r, c + half_w]
                hl = coeffs[r + half_h, c]
                hh = coeffs[r + half_h, c + half_w]
                scratch[2 * r, 2 * c] = (ll + lh + hl + hh) / 2.0
                scratch[2 * r, 2 * c + 1] = (ll - lh + hl - hh) / 2.0
                scratch[2 * r + 1, 2 * c] = (ll + lh - hl - hh) / 2.0
                scratch[2 * r + 1, 2 * c + 1] = (ll - lh - hl + hh) / 2.0
        for r in range(height):
            for c in range(width):
                coeffs[r, c] = scratch[r, c]
        height *= 2
        width *= 2


cdef cnp.ndarray dwt_validate_image(object image, bint embedding):
    """
    Проверяет яркостную матрицу dwt и подготавливает непрерывный массив float64.

    Args:
        image: матрица Y формы (512, 512) с конечными значениями uint8 или float64.
        embedding: включает проверку диапазона пикселей 0…255 для встраивания.

    Returns:
        np.ndarray: непрерывная яркостная матрица float64 без преобразования цвета.
    """
    if image is None:
        raise ValueError("input_image is required")
    arr = np.asarray(image)
    if arr.shape != (512, 512):
        raise ValueError("input_image must be a grayscale Y plane of shape (512, 512)")
    if arr.dtype not in (np.dtype(np.float64), np.dtype(np.uint8)):
        raise TypeError("input_image must have dtype float64 or uint8")
    if not np.all(np.isfinite(arr)):
        raise ValueError("input_image must contain only finite values")
    if embedding and (np.any(arr < 0) or np.any(arr > 255)):
        raise ValueError("embedding input must lie in [0, 255]")
    return np.ascontiguousarray(arr, dtype=np.float64)


cdef cnp.ndarray dwt_validate_bits(object watermark):
    """
    Проверяет ровно 256 битов без неявного преобразования dtype.

    Args:
        watermark: одномерный массив uint8 с битами 0 и 1.

    Returns:
        np.ndarray: непрерывный массив 256 битов uint8.
    """
    arr = np.asarray(watermark)
    if arr.ndim != 1 or arr.size != 256:
        raise ValueError("watermark_bits must be a one-dimensional array of exactly 256 bits")
    if arr.dtype != np.uint8:
        raise TypeError("watermark_bits must have dtype uint8")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("watermark_bits must contain only 0 and 1")
    return np.ascontiguousarray(arr)


cdef object dwt_key_material(object key):
    """
    Создаёт три независимых ключевых потока без глобального состояния RNG.

    Args:
        key: целое число от 0 до 2**128 - 1.

    Returns:
        tuple: перестановка 4096 позиций, опорные векторы формы (256, 32)
            и доли смещения длины 256; генераторы PCG64 созданы через SeedSequence.
    """
    key = dwt_integer("key", key, 0, (1 << 128) - 1)
    s_perm, s_u, s_d = np.random.SeedSequence(key).spawn(3)
    permutation = np.random.Generator(np.random.PCG64(s_perm)).permutation(4096)
    reference = np.random.Generator(np.random.PCG64(s_u)).standard_normal((256, 32))
    eta = 0.5 * np.random.Generator(np.random.PCG64(s_d)).random(256) - 0.25
    return np.ascontiguousarray(permutation, dtype=np.intp), reference, eta


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void dwt_prepare_core(const double[:, ::1] coeffs, const cnp.intp_t[::1] permutation,
                        const double[:, ::1] reference, double[:, ::1] unit,
                        double[:, ::1] tangent, double[:, ::1] stats,
                        cnp.uint8_t[::1] flags) noexcept nogil:
    """
    Готовит исходные векторы до модификации любого поддиапазона.

    Args:
        coeffs: исходная матрица Haar float64 формы (512, 512), три уровня.
        permutation: ключевая перестановка 4096 позиций.
        reference: ключевые опорные векторы формы (256, 32).
        unit: выходные единичные опорные векторы формы (256, 32).
        tangent: выходные ортогональные направления формы (256, 32).
        stats: выходные корреляции, нормы и проекции формы (256, 4).
        flags: выходные битовые маски вырожденных случаев длины 256.
    """
    cdef dwt_vector x
    cdef int j, k, index, r, c, offset
    for j in range(256):
        offset = (j % 128) * 32
        for k in range(32):
            index = <int>permutation[offset + k]
            r, c = index // 64, index % 64
            if j < 128:
                x[k] = coeffs[r + 64, c + 64] - coeffs[r, c + 64]
            else:
                x[k] = coeffs[r + 64, c] - coeffs[r + 64, c + 64]
        flags[j] = dwt_prepare_vector(x, &reference[j, 0], &unit[j, 0],
                                        &tangent[j, 0], &stats[j, 0])


cdef object dwt_render(cnp.ndarray coefficients, const double[:, ::1] targets):
    """
    Синтезирует вещественное и округлённое изображения из исходного спектра.

    Args:
        coefficients: исходная матрица Haar float64 формы (512, 512), три уровня.
        targets: две целевые матрицы разностей формы (2, 4096) без перестановки.

    Returns:
        tuple: два новых массива float64; второй округлён половинами от нуля
            и ограничен диапазоном 0…255 для сохранения в uint8.
    """
    cdef cnp.ndarray result = coefficients.copy()
    cdef cnp.ndarray scratch_array = np.empty((512, 512), dtype=np.float64)
    cdef cnp.ndarray pixels_array = np.empty((512, 512), dtype=np.float64)
    cdef double[:, ::1] result_view = result
    cdef double[:, ::1] scratch = scratch_array
    cdef double[:, ::1] pixels = pixels_array
    with nogil:
        dwt_merge_bands(result_view, targets)
        apply_haar_idwt(result_view, scratch, 3)
        dwt_round_pixels(result_view, pixels)
    return result, pixels_array


cdef object dwt_calibrate(cnp.ndarray image, cnp.ndarray coefficients,
                        const double[:, ::1] unit, const double[:, ::1] tangent,
                        const double[:, ::1] stats, const cnp.intp_t[::1] permutation,
                        const double[::1] eta, const cnp.uint8_t[::1] bits,
                        double[:, ::1] targets, dwt_embed_core_callback embed_core):
    """
    Выбирает h полным перебором по отклонению PSNR от 42 дБ после uint8.

    Args:
        image: исходная целочисленная матрица Y float64 формы (512, 512).
        coefficients: исходная матрица Haar float64 формы (512, 512).
        unit: неизменные единичные опорные векторы формы (256, 32).
        tangent: неизменные ортогональные направления формы (256, 32).
        stats: неизменные корреляции, нормы и проекции формы (256, 4).
        permutation: ключевая перестановка 4096 позиций.
        eta: ключевые доли смещения длины 256.
        bits: проверенные 256 битов uint8.
        targets: рабочий выходной буфер целевых разностей формы (2, 4096).
        embed_core: Cython-ядро встраивания, вызываемое без GIL.

    Returns:
        tuple: выбранный h, SSE, число допустимых кандидатов и полных синтезов.
            Перебираются h=1…65536, при равном отклонении выбирается меньший h.
            У границ округления проверяется полный синтез; допуск PSNR 0,01 дБ.
            BER не вычисляется и не участвует в выборе.
    """
    if np.any(image != np.floor(image)):
        raise ValueError("automatic PSNR calibration requires integer-valued input pixels")
    cdef cnp.ndarray costs_array = np.empty((4096, 4, 511), dtype=np.uint32)
    cdef cnp.uint32_t[:, :, ::1] costs = costs_array
    cdef const double[:, ::1] source = image
    cdef const double[:, ::1] coeffs = coefficients
    cdef int h, best_h = 0, valid_count = 0, full_count = 0
    cdef long long sse, best_sse = 0
    cdef double psnr, error, best_error = float("inf")
    cdef bint valid, near_half
    with nogil:
        dwt_rounding_cost(source, costs)
    for h in range(1, 65537):
        if h % 1024 == 0:
            PyErr_CheckSignals()
        with nogil:
            valid = embed_core(unit, tangent, stats, permutation, eta, bits, h, targets)
            if valid:
                sse = dwt_rounding_sse(coeffs, targets, costs, &near_half)
        if not valid:
            continue
        valid_count += 1
        if near_half:
            _, pixels = dwt_render(coefficients, targets)
            sse = int(np.sum((pixels - image) ** 2))
            full_count += 1
        if sse == 0:
            continue
        psnr = 10.0 * log10(65025.0 * 262144.0 / sse)
        error = fabs(psnr - 42.0)
        if error < best_error:
            best_error, best_h, best_sse = error, h, sse
    if best_h == 0 or best_error > 0.01:
        raise RuntimeError(
            f"dwt target 42 +/- 0.01 dB not reached: best h={best_h}, "
            f"PSNR error={best_error} dB; no calibrated container returned"
        )
    return best_h, best_sse, valid_count, full_count


cdef object dwt_integer(object name, object value, object lower, object upper):
    """
    Проверяет целочисленный параметр dwt и его диапазон.

    Args:
        name: имя параметра для сообщения об ошибке.
        value: значение с поддержкой целочисленного индекса; bool не допускается.
        lower: включительная нижняя граница.
        upper: включительная верхняя граница.

    Returns:
        result: проверенное целое число в диапазоне [lower, upper].
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        value = dwt_operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if not lower <= value <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}], got {value}")
    return value


cdef double dwt_quantize(double value, double delta, double dither, int bit) noexcept nogil:
    """Выбирает ближайшее допустимое слово dwt; половины округляет от нуля.

    Args:
        value: нормированное скалярное произведение в диапазоне [-1, 1].
        delta: проверенный общий шаг, 0 < delta <= 1.
        dither: ключевое смещение в [-delta/4, delta/4).
        bit: номер кодовой книги, 0 или 1.
    """
    cdef double offset = dither + bit * delta / 2.0
    cdef double scaled = (value - dither) / delta - bit / 2.0
    cdef double k = floor(scaled + 0.5) if scaled >= 0 else -floor(-scaled + 0.5)
    cdef double lower = ceil((-1.0 - offset) / delta)
    cdef double upper = floor((1.0 - offset) / delta)
    cdef double result
    if k < lower:
        k = lower
    elif k > upper:
        k = upper
    result = k * delta + offset
    if result < -1.0:
        result += delta
    elif result > 1.0:
        result -= delta
    return result


cdef int dwt_prepare_vector(const double x[32], const double u[32],
                             double unit[32], double tangent[32], double stats[4]) noexcept nogil:
    """Готовит ортонормальный базис и проекции исходного вектора dwt.

    Args:
        x: исходные 32 коэффициента матрицы разностей.
        u: ключевые 32 нормальные случайные величины.
        unit: выходной единичный опорный вектор; при нулевом u используется e0.
        tangent: выходное единичное ортогональное направление.
        stats: выход [feature, norm_x, dot(x, unit), dot(x, tangent)].

    Returns:
        int: битовая маска: 1 — нулевой x, 2 — параллельный x, 4 — нулевой u.
    """
    cdef int j, axis = 0, flags = 0
    cdef double nx = 0.0, nu = 0.0, feature = 0.0, nv = 0.0
    cdef double pu = 0.0, pv = 0.0, value
    for j in range(32):
        nx += x[j] * x[j]
        nu += u[j] * u[j]
    nx, nu = sqrt(nx), sqrt(nu)
    for j in range(32):
        unit[j] = u[j] / nu if nu > 1e-12 else (1.0 if j == 0 else 0.0)
    if nu <= 1e-12:
        flags |= 4
    if nx > 1e-12:
        for j in range(32):
            feature += (x[j] / nx) * unit[j]
        feature = min(1.0, max(-1.0, feature))
        for j in range(32):
            tangent[j] = x[j] / nx - feature * unit[j]
            nv += tangent[j] * tangent[j]
        nv = sqrt(nv)
    else:
        flags |= 1
    if nv <= 1e-12:
        if nx > 1e-12:
            flags |= 2
        for j in range(1, 32):
            if fabs(unit[j]) < fabs(unit[axis]):
                axis = j
        nv = 0.0
        for j in range(32):
            value = (1.0 if j == axis else 0.0) - unit[axis] * unit[j]
            tangent[j] = value
            nv += value * value
        nv = sqrt(nv)
    for j in range(32):
        tangent[j] /= nv
        pu += x[j] * unit[j]
        pv += x[j] * tangent[j]
    stats[0], stats[1], stats[2], stats[3] = feature, nx, pu, pv
    return flags


cdef bint dwt_embed_vector(const double unit[32], const double tangent[32],
                            const double stats[4], int bit, double delta,
                            double dither, double output[32]) noexcept nogil:
    """Встраивает бит формулами (7)-(15), сохраняя проекционную норму.

    Args:
        unit, tangent, stats: базис и проекции из dwt_prepare_vector.
        bit: целевой бит 0 или 1.
        delta, dither: шаг и ключевое смещение квантователя.
        output: выходной вектор из 32 изменённых коэффициентов.

    Returns:
        bool: False при неположительной проекции ненулевого исходного вектора.
    """
    cdef double q = dwt_quantize(stats[0], delta, dither, bit)
    cdef double sine = sqrt(max(0.0, 1.0 - q * q))
    cdef double norm = 0.0, rho, factor
    cdef int j
    for j in range(32):
        output[j] = q * unit[j] + sine * tangent[j]
        norm += output[j] * output[j]
    norm = sqrt(norm)
    if stats[1] <= 1e-12:
        rho = sqrt(32.0)
    else:
        rho = (q * stats[2] + sine * stats[3]) / norm
        if rho <= 1e-12:
            return False
    factor = rho / norm
    for j in range(32):
        output[j] *= factor
    return True


cdef int dwt_decode_vector(const double x[32], const double u[32], double delta,
                             double dither, int* erased, int* ambiguous,
                             double* margin) noexcept nogil:
    """Декодирует ближайшую книгу без исходника; стирания дают бит 0.

    Args:
        x: полученный вектор из 32 коэффициентов.
        u: воспроизведённый ключевой вектор.
        delta, dither: согласованные шаг и смещение.
        erased, ambiguous: выходные флаги нулевой нормы и равных расстояний.
        margin: выходная абсолютная разность расстояний до двух книг.
    """
    cdef double nx = 0.0, nu = 0.0, feature = 0.0, e0, e1
    cdef int j
    erased[0], ambiguous[0], margin[0] = 0, 0, 0.0
    for j in range(32):
        nx += x[j] * x[j]
        nu += u[j] * u[j]
    nx, nu = sqrt(nx), sqrt(nu)
    if nx <= 1e-12:
        erased[0] = 1
        return 0
    if nu <= 1e-12:
        feature = x[0] / nx
    else:
        for j in range(32):
            feature += (x[j] / nx) * (u[j] / nu)
    feature = min(1.0, max(-1.0, feature))
    e0 = fabs(feature - dwt_quantize(feature, delta, dither, 0))
    e1 = fabs(feature - dwt_quantize(feature, delta, dither, 1))
    ambiguous[0] = e0 == e1
    margin[0] = fabs(e0 - e1)
    return 0 if e0 <= e1 else 1


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void dwt_merge_bands(double[:, ::1] coeffs, const double[:, ::1] targets) noexcept nogil:
    """Минимизирует MSE трёх поддиапазонов при двух заданных разностях.

    Args:
        coeffs: изменяемые исходные коэффициенты Haar 512x512, три уровня.
        targets: две построчные матрицы разностей формы (2, 4096), уже без перестановки.
    """
    cdef int r, c, i
    cdef double a, b, h, d1, d2
    for r in range(64):
        for c in range(64):
            i = 64 * r + c
            a, b, h = coeffs[r, c + 64], coeffs[r + 64, c], coeffs[r + 64, c + 64]
            d1, d2 = targets[0, i] - (h - a), targets[1, i] - (b - h)
            coeffs[r, c + 64] = a - (2.0 * d1 + d2) / 3.0
            coeffs[r + 64, c] = b + (d1 + 2.0 * d2) / 3.0
            coeffs[r + 64, c + 64] = h + (d1 - d2) / 3.0


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void dwt_round_pixels(const double[:, ::1] source, double[:, ::1] output) noexcept nogil:
    """Округляет половины от нуля и ограничивает пиксели до преобразования uint8.

    Args:
        source: вещественное изображение после обратной DWT.
        output: отдельный выходной буфер той же формы, целочисленные значения float64.
    """
    cdef Py_ssize_t r, c
    cdef double x
    for r in range(source.shape[0]):
        for c in range(source.shape[1]):
            x = source[r, c]
            x = floor(x + 0.5) if x >= 0 else -floor(-x + 0.5)
            output[r, c] = min(255.0, max(0.0, x))


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void dwt_rounding_cost(const double[:, ::1] source,
                             cnp.uint32_t[:, :, ::1] costs) noexcept nogil:
    """Кэширует точную SSE целочисленных сдвигов каждого квадранта 4x4.

    Args:
        source: проверенное целочисленное изображение 512x512 в диапазоне 0..255.
        costs: выход (4096, 4, 511); последний индекс соответствует сдвигу -255..255.

    Сдвиги за этим диапазоном дают ту же сатурацию. Кэш ускоряет полный
    перебор h; изменение коэффициентов уровня 3 постоянно на квадрантах 4x4.
    """
    cdef int hist[256]
    cdef int cell, quadrant, r0, c0, r, c, n, pos_count, neg_count
    cdef unsigned int positive, negative
    for cell in range(4096):
        for quadrant in range(4):
            for n in range(256):
                hist[n] = 0
            r0 = (cell // 64) * 8 + (quadrant // 2) * 4
            c0 = (cell % 64) * 8 + (quadrant % 2) * 4
            for r in range(r0, r0 + 4):
                for c in range(c0, c0 + 4):
                    hist[<int>source[r, c]] += 1
            positive, negative = 0, 0
            pos_count, neg_count = 16 - hist[255], 16 - hist[0]
            costs[cell, quadrant, 255] = 0
            for n in range(1, 256):
                positive += (2 * n - 1) * pos_count
                negative += (2 * n - 1) * neg_count
                costs[cell, quadrant, 255 + n] = positive
                costs[cell, quadrant, 255 - n] = negative
                pos_count -= hist[255 - n]
                neg_count -= hist[n]


@cython.boundscheck(False)
@cython.wraparound(False)
cdef long long dwt_rounding_sse(const double[:, ::1] coeffs,
                                 const double[:, ::1] targets,
                                 const cnp.uint32_t[:, :, ::1] costs,
                                 bint* near_half) noexcept nogil:
    """Оценивает SSE после uint8 без повторного синтеза 512x512 для каждого h.

    Args:
        coeffs: исходные коэффициенты Haar 512x512.
        targets: две требуемые матрицы разностей формы (2, 4096).
        costs: кэш dwt_rounding_cost.
        near_half: флаг необходимости полного синтеза у границы округления.

    Returns:
        int: сумма квадратов ошибок по всем пикселям после ограничения диапазона.
    """
    cdef int i, r, c, q, shift
    cdef double d1, d2, da, db, dh, change[4], rounded
    cdef long long total = 0
    near_half[0] = False
    for i in range(4096):
        r, c = i // 64, i % 64
        d1 = targets[0, i] - (coeffs[r + 64, c + 64] - coeffs[r, c + 64])
        d2 = targets[1, i] - (coeffs[r + 64, c] - coeffs[r + 64, c + 64])
        da, db, dh = -(2.0 * d1 + d2) / 3.0, (d1 + 2.0 * d2) / 3.0, (d1 - d2) / 3.0
        change[0] = (da + db + dh) / 8.0
        change[1] = (-da + db - dh) / 8.0
        change[2] = (da - db - dh) / 8.0
        change[3] = (-da - db + dh) / 8.0
        for q in range(4):
            rounded = floor(change[q] + 0.5)
            if fabs(change[q] + 0.5 - rounded) < 1e-9:
                near_half[0] = True
            shift = <int>min(255.0, max(-255.0, rounded))
            total += costs[i, q, shift + 255]
    return total


cdef cnp.ndarray contourlet_validate_image(object image):
    """Accept paper-style grayscale uint8 or DCT-style YCbCr float64."""
    if image is None:
        raise ValueError("input_image is required")
    arr = np.asarray(image)
    if arr.ndim == 2 and arr.dtype == np.uint8:
        pass
    elif arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.float64:
        if not np.all(np.isfinite(arr)):
            raise ValueError("input_image must contain only finite YCbCr values")
    else:
        raise TypeError("input_image must be grayscale uint8 or YCbCr float64")
    if arr.shape[0] < 16 or arr.shape[1] < 16:
        raise ValueError("input_image must contain at least one 16x16 block")
    return np.ascontiguousarray(arr)


cdef cnp.ndarray contourlet_luma(object image):
    """Return a separate float64 luminance plane for block processing."""
    arr = np.asarray(image)
    return np.array(arr if arr.ndim == 2 else arr[:, :, 0], dtype=np.float64, order="C", copy=True)


cdef cnp.ndarray contourlet_merge_luma(object original, object marked_luma):
    """Preserve chroma and the input type; quantize only the grayscale path."""
    result = np.array(original, order="C", copy=True)
    if result.ndim == 2:
        result[:] = np.clip(np.rint(marked_luma), 0, 255).astype(np.uint8)
    else:
        result[:, :, 0] = marked_luma
    return result


cdef cnp.ndarray contourlet_validate_bits(object watermark):
    if watermark is None:
        raise ValueError("watermark_bits is required")
    bits = np.asarray(watermark)
    if bits.ndim != 1:
        raise ValueError("watermark_bits must be one-dimensional")
    if bits.dtype != np.uint8:
        raise TypeError("watermark_bits must have dtype uint8")
    if bits.size == 0:
        raise ValueError("watermark_bits must not be empty")
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("watermark_bits must contain only 0 and 1")
    return np.ascontiguousarray(bits)


cdef double contourlet_validate_a3(object value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise TypeError("a3 must be a finite number") from None
    if not np.isfinite(value) or not 1.3 < value <= 2.0:
        raise ValueError("a3 must be in the paper's practical range (1.3, 2.0]")
    return value


cdef object contourlet_select_blocks(object luma, Py_ssize_t count):
    """Rank 16x16 blocks by Shannon entropy; break ties in raster order."""
    image = np.asarray(luma)
    height, width = image.shape
    blocks_w = width // 16
    capacity = (height // 16) * blocks_w
    if not 1 <= count <= capacity:
        raise ValueError(f"watermark needs {count} blocks, capacity is {capacity}")
    pixels = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    entropy = np.empty(capacity, dtype=np.float64)
    for index in range(capacity):
        row, column = divmod(index, blocks_w)
        block = pixels[row * 16:(row + 1) * 16, column * 16:(column + 1) * 16]
        counts = np.bincount(block.ravel(), minlength=256)
        probabilities = counts[counts > 0] / 256.0
        entropy[index] = -np.sum(probabilities * np.log2(probabilities))
    selected = np.argsort(-entropy, kind="stable")[:count]
    return np.sort(selected).astype(np.int32)


cdef object contourlet_decompose(object block):
    """Three 9-7 Laplacian-pyramid levels; eight PKVA directions at the finest scale."""
    try:
        import pycontourlet.PyContourlet as ct
    except ImportError:
        raise RuntimeError("Akhaee Contourlet requires pycontourlet") from None
    h, g = ct.pfilters("9-7")
    low1, band1 = ct.lpdec(np.asarray(block, dtype=np.float64), h, g)
    low2, band2 = ct.lpdec(low1, h, g)
    low3, band3 = ct.lpdec(low2, h, g)
    directions = ct.dfbdec_l(band1, "pkva", 3)
    return low3, band3, band2, directions


cdef cnp.ndarray contourlet_reconstruct(object coefficients):
    import pycontourlet.PyContourlet as ct
    low3, band3, band2, directions = coefficients
    h, g = ct.pfilters("9-7")
    low2 = ct.lprec(low3, band3, h, g)
    low1 = ct.lprec(low2, band2, h, g)
    band1 = ct.dfbrec_l(directions, "pkva")
    return np.asarray(ct.lprec(low1, band1, h, g), dtype=np.float64)


cdef int contourlet_select_subband(object directions):
    """Energy is the sum of squared coefficients; ties choose the first direction."""
    return int(np.argmax([np.sum(np.square(np.asarray(band))) for band in directions]))


cdef object contourlet_fit_ggd(object coefficients):
    """Paper (23), (26): kurtosis shape estimate and ML scale estimate."""
    from scipy.optimize import brentq
    from scipy.special import gammaln, logsumexp

    values = np.asarray(coefficients, dtype=np.float64).ravel()
    second = float(np.mean(values * values))
    if second <= 1e-24:
        return 2.0, 1e-12
    kurtosis = float(np.mean(np.square(values * values)) / (second * second))

    def log_theoretical_kurtosis(beta):
        return gammaln(1.0 / beta) + gammaln(5.0 / beta) - 2.0 * gammaln(3.0 / beta)

    lower, upper = 0.1, 20.0
    target = np.log(kurtosis)
    if target >= log_theoretical_kurtosis(lower):
        beta = lower
    elif target <= log_theoretical_kurtosis(upper):
        beta = upper
    else:
        beta = float(brentq(lambda value: log_theoretical_kurtosis(value) - target,
                            lower, upper, xtol=1e-12))
    nonzero = np.abs(values[values != 0.0])
    log_sum = logsumexp(beta * np.log(nonzero))
    log_sigma = (
        0.5 * (gammaln(3.0 / beta) - gammaln(1.0 / beta))
        + (np.log(beta / values.size) + log_sum) / beta
    )
    return beta, float(np.exp(log_sigma))


cdef object contourlet_strength(object coefficients, double a3, int bit):
    """Paper (12)-(15): multiply every coefficient of the selected direction."""
    values = np.asarray(coefficients, dtype=np.float64)
    a1 = 1.3 - a3
    if bit == 1:
        factor = a1 * np.exp(-0.05 * np.abs(values)) + a3
    else:
        factor = (-a1 / (a3 * a3)) * np.exp(-0.05 * np.abs(values)) + 1.0 / a3
    return values * factor


def _contourlet_log_density(observed, beta, sigma_x, a3, bit):
    """Log of (5), using the inverse of w=x*f(x) solved by Newton iteration."""
    from scipy.special import gammaln

    y = np.asarray(observed, dtype=np.float64)
    magnitude = np.abs(y)
    a1 = 1.3 - a3
    amplitude, offset = (a1, a3) if bit else (-a1 / (a3 * a3), 1.0 / a3)
    x = magnitude / (amplitude * np.exp(-0.05 * magnitude) + offset)
    for _ in range(24):
        exponent = np.exp(-0.05 * x)
        factor = amplitude * exponent + offset
        derivative = factor - 0.05 * amplitude * x * exponent
        correction = (x * factor - magnitude) / derivative
        x = np.maximum(0.0, x - correction)
        if np.max(np.abs(correction)) < 1e-11:
            break
    exponent = np.exp(-0.05 * x)
    derivative = amplitude * exponent + offset - 0.05 * amplitude * x * exponent
    log_alpha = 0.5 * (gammaln(3.0 / beta) - gammaln(1.0 / beta)) - np.log(sigma_x)
    log_constant = np.log(beta) + log_alpha - np.log(2.0) - gammaln(1.0 / beta)
    return log_constant - np.power(np.exp(log_alpha) * x, beta) - np.log(derivative)


cdef int contourlet_detect(object coefficients, double beta, double sigma_x,
                           double a3, double noise_std, double decision_threshold,
                           double coefficient_llr_clip):
    """ML score (20)-(22); optionally bound each coefficient's log-likelihood."""
    from scipy.special import logsumexp

    observed = np.asarray(coefficients, dtype=np.float64).ravel()
    if noise_std == 0.0:
        one = _contourlet_log_density(observed, beta, sigma_x, a3, 1)
        zero = _contourlet_log_density(observed, beta, sigma_x, a3, 0)
    else:
        offset = 1.5 * noise_std
        one = logsumexp(np.stack((
            _contourlet_log_density(observed - offset, beta, sigma_x, a3, 1),
            np.log(2.0) + _contourlet_log_density(observed, beta, sigma_x, a3, 1),
            _contourlet_log_density(observed + offset, beta, sigma_x, a3, 1),
        )), axis=0) - np.log(4.0)
        zero = logsumexp(np.stack((
            _contourlet_log_density(observed - offset, beta, sigma_x, a3, 0),
            np.log(2.0) + _contourlet_log_density(observed, beta, sigma_x, a3, 0),
            _contourlet_log_density(observed + offset, beta, sigma_x, a3, 0),
        )), axis=0) - np.log(4.0)
    return int(np.sum(np.clip(one - zero, -coefficient_llr_clip,
                              coefficient_llr_clip)) >= decision_threshold)

cdef cnp.ndarray dft_validate_image(object image):
    """
    Проверяет одноканальный контейнер DFT 512x512 без скрытых преобразований.

    Args:
        image: массив uint8 формы (512, 512); допускаются strided и readonly.

    Returns:
        np.ndarray: непрерывный массив с исходными пикселями.
    """
    if image is None:
        raise ValueError("input_image is required")
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.shape != (512, 512):
        raise ValueError("input_image must have shape (512, 512) in grayscale")
    if arr.dtype != np.uint8:
        raise TypeError("input_image must have dtype uint8")
    return np.ascontiguousarray(arr)


cdef cnp.ndarray dft_validate_bits(object watermark):
    """
    Проверяет ровно 64 неизвестных принимающей стороне бита.

    Args:
        watermark: одномерный массив uint8 со значениями 0 и 1.

    Returns:
        np.ndarray: непрерывный массив из 64 битов.
    """
    arr = np.asarray(watermark)
    if arr.ndim != 1 or arr.size != 64:
        raise ValueError("watermark_bits must be a one-dimensional array of exactly 64 bits")
    if arr.dtype != np.uint8:
        raise TypeError("watermark_bits must have dtype uint8")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("watermark_bits must contain only 0 and 1")
    return np.ascontiguousarray(arr)


cdef bytes dft_validate_key(object key):
    """
    Проверяет ключ без неявного хеширования пользовательской строки.

    Args:
        key: ровно 32 bytes либо строка из 64 шестнадцатеричных цифр.

    Returns:
        bytes: 256-битный ключ протокола.
    """
    if isinstance(key, str):
        if len(key) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in key):
            raise ValueError("key must contain exactly 64 hexadecimal digits")
        key = bytes.fromhex(key)
    if not isinstance(key, bytes):
        raise TypeError("key must be 32 bytes or a 64-digit hexadecimal string")
    if len(key) != 32:
        raise ValueError("key must contain exactly 32 bytes")
    return key


cdef double dft_validate_strength(object value):
    """
    Проверяет согласованную среднюю силу tau.

    Args:
        value: конечное число в диапазоне (0, 0.95].

    Returns:
        double: значение tau для декодера.
    """
    if value is None:
        raise ValueError("strength from embedding metadata is required")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("strength must be a real number, not bool")
    cdef double strength = float(value)
    if not isfinite(strength) or not 0.0 < strength <= 0.95:
        raise ValueError("strength must be finite and in (0, 0.95]")
    return strength


cdef object dft_layout():
    """
    Строит независимую полуоткрытую полосу DFT и 16 областей Вейбулла.

    Returns:
        tuple: знаковые координаты (v, u) intp формы (18960, 2)
            в лексикографическом порядке и номера областей intp длины 18960.
    """
    cdef cnp.ndarray coordinates = np.empty((18960, 2), dtype=np.intp)
    cdef cnp.ndarray zone_array = np.empty(18960, dtype=np.intp)
    cdef cnp.intp_t[:, ::1] coords = coordinates
    cdef cnp.intp_t[::1] zones = zone_array
    cdef int v, u, distance, av, sector, index = 0
    cdef double slope
    for v in range(-158, 159):
        if v == 0:
            continue
        av = -v if v < 0 else v
        for u in range(1, 159):
            distance = av + u
            if distance < 80 or distance >= 160:
                continue
            slope = <double>av / u
            if slope < 0.41421356237309503:
                sector = 0
            elif slope < 1.0:
                sector = 1
            elif slope < 2.414213562373095:
                sector = 2
            else:
                sector = 3
            coords[index, 0], coords[index, 1] = v, u
            zones[index] = 8 * (v > 0) + 4 * (distance >= 120) + sector
            index += 1
    return coordinates, zone_array


cdef object dft_word(object template, unsigned long long counter):
    """Возвращает uint64 из первых восьми байтов очередного HMAC-блока."""
    block = template.copy()
    block.update(int(counter).to_bytes(8, "big"))
    return int.from_bytes(block.digest()[:8], "big")


cdef object dft_generate_key_material(bytes key):
    """
    Восстанавливает вещественную несущую и несмещённую перестановку по ключу.

    Args:
        key: проверенные 32 байта; глобальный RNG и кеш сообщения не используются.

    Returns:
        tuple: перестановка intp и несущая float64 длины 18960.
    """
    cdef cnp.ndarray permutation_array = np.arange(18960, dtype=np.intp)
    cdef cnp.ndarray carrier_array = np.empty(18960, dtype=np.float64)
    cdef cnp.intp_t[::1] permutation = permutation_array
    cdef double[::1] carrier = carrier_array
    cdef int j, size, selected
    cdef cnp.intp_t temporary
    cdef unsigned long long counter = 0
    cdef uint64_t word, integer
    cdef object span = 1 << 64
    cdef object limit, candidate
    template = hmac.new(key, b"barni-dft-v01/carrier\x00", hashlib.sha256)
    for j in range(18960):
        word = dft_word(template, j)
        integer = word >> 12
        carrier[j] = ldexp(<double>(2 * integer + 1), -52) - 1.0
    template = hmac.new(key, b"barni-dft-v01/perm\x00", hashlib.sha256)
    for j in range(18959, 0, -1):
        size = j + 1
        limit = (span // size) * size
        while True:
            candidate = dft_word(template, counter)
            counter += 1
            if candidate < limit:
                break
        selected = candidate % size
        temporary = permutation[j]
        permutation[j] = permutation[selected]
        permutation[selected] = temporary
    return permutation_array, carrier_array


@lru_cache(maxsize=8)
def dft_cached_key_material(bytes key):
    """Кеширует только неизменные производные ключа; изображений и битов здесь нет."""
    permutation, carrier = dft_generate_key_material(key)
    permutation.setflags(write=False)
    carrier.setflags(write=False)
    return permutation, carrier


cdef object dft_key_material(bytes key):
    """Возвращает неизменные ключевые массивы для серии независимых атак."""
    return dft_cached_key_material(key)


cdef int dft_reflect(int index) noexcept nogil:
    """Отражает координату окна [-4, 515] без повторения граничного пикселя."""
    if index < 0:
        return -index
    if index > 511:
        return 1022 - index
    return index


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint dft_build_mask(const cnp.uint8_t[:, ::1] image, double[:, ::1] mask) noexcept nogil:
    """
    Строит дисперсионную маску 9x9 с отражением и нижним уровнем 0.50.

    Args:
        image: исходные пиксели uint8 формы (512, 512).
        mask: выходной буфер float64 той же формы.

    Returns:
        bool: False для постоянного изображения, True при успехе.
    """
    cdef int y, x, dy, dx, row, col
    cdef double mean, variance, difference, maximum = 0.0
    for y in range(512):
        for x in range(512):
            mean = 0.0
            for dy in range(-4, 5):
                row = dft_reflect(y + dy)
                for dx in range(-4, 5):
                    mean += image[row, dft_reflect(x + dx)]
            mean /= 81.0
            variance = 0.0
            for dy in range(-4, 5):
                row = dft_reflect(y + dy)
                for dx in range(-4, 5):
                    col = dft_reflect(x + dx)
                    difference = image[row, col] - mean
                    variance += difference * difference
            variance /= 81.0
            mask[y, x] = variance
            if variance > maximum:
                maximum = variance
    if maximum == 0.0:
        return False
    for y in range(512):
        for x in range(512):
            mask[y, x] = 0.25 + 0.75 * mask[y, x] / maximum
            mask[y, x] = (mask[y, x] + 0.5) / 1.5
    return True


@cython.boundscheck(False)
@cython.wraparound(False)
cdef double dft_shape_equation(const double[::1] logs, int start, int stop,
                                double mean_log, double beta) noexcept nogil:
    """Вычисляет уравнение формы Вейбулла на непрерывном диапазоне логарифмов."""
    cdef int i
    cdef double weight, total = 0.0, weighted_log = 0.0
    for i in range(start, stop):
        weight = exp(beta * logs[i])
        total += weight
        weighted_log += weight * logs[i]
    return 1.0 / beta + mean_log - weighted_log / total


@cython.boundscheck(False)
@cython.wraparound(False)
cdef int dft_fit_core(const double[::1] magnitudes, const cnp.intp_t[::1] zones,
                       double[::1] logs, double[:, ::1] parameters,
                       double[::1] normalized) noexcept nogil:
    """
    Оценивает 16 ограниченных двухпараметрических распределений Вейбулла.

    Args:
        magnitudes: исходные модули 18960 независимых коэффициентов.
        zones: номера зон в том же порядке.
        logs: рабочий буфер 18960 логарифмов, сгруппированных стабильно по зонам.
        parameters: выход (16, 2), столбцы alpha и beta.
        normalized: выход (y/alpha)**beta; исходные нули остаются нулями.

    Returns:
        int: 0 при успехе, номер пустой зоны + 1 либо -1 при численной ошибке.
    """
    cdef int counts[16]
    cdef int offsets[17]
    cdef int cursors[16]
    cdef double scales[16]
    cdef double log_alpha[16]
    cdef int i, r, start, stop, iteration
    cdef double value, mean_log, lower, upper, middle, beta, total
    for r in range(16):
        counts[r] = 0
        scales[r] = 0.0
    for i in range(18960):
        r = zones[i]
        counts[r] += 1
        if magnitudes[i] > scales[r]:
            scales[r] = magnitudes[i]
    offsets[0] = 0
    for r in range(16):
        if scales[r] == 0.0:
            return r + 1
        offsets[r + 1] = offsets[r] + counts[r]
        cursors[r] = offsets[r]
    for i in range(18960):
        r = zones[i]
        value = magnitudes[i] / scales[r]
        if value < 1e-12:
            value = 1e-12
        logs[cursors[r]] = log(value)
        cursors[r] += 1
    for r in range(16):
        start, stop = offsets[r], offsets[r + 1]
        mean_log = 0.0
        for i in range(start, stop):
            mean_log += logs[i]
        mean_log /= counts[r]
        lower, upper = 0.2, 10.0
        if dft_shape_equation(logs, start, stop, mean_log, lower) <= 0.0:
            beta = lower
        elif dft_shape_equation(logs, start, stop, mean_log, upper) >= 0.0:
            beta = upper
        else:
            for iteration in range(80):
                middle = (lower + upper) / 2.0
                if dft_shape_equation(logs, start, stop, mean_log, middle) > 0.0:
                    lower = middle
                else:
                    upper = middle
            beta = (lower + upper) / 2.0
        total = 0.0
        for i in range(start, stop):
            total += exp(beta * logs[i])
        log_alpha[r] = log(scales[r]) + (log(total) - log(<double>counts[r])) / beta
        parameters[r, 0] = exp(log_alpha[r])
        parameters[r, 1] = beta
        if not isfinite(parameters[r, 0]) or parameters[r, 0] <= 0.0 or not isfinite(beta):
            return -1
    for i in range(18960):
        r = zones[i]
        if magnitudes[i] == 0.0:
            normalized[i] = 0.0
        else:
            normalized[i] = exp(parameters[r, 1] * (log(magnitudes[i]) - log_alpha[r]))
        if not isfinite(normalized[i]):
            return -1
    return 0


cdef object dft_fit_weibull(cnp.ndarray magnitudes, cnp.ndarray zones):
    """
    Выделяет буферы для слепого оценивания и переводит ошибки в исключения.

    Args:
        magnitudes: непрерывный float64-массив 18960 модулей.
        zones: непрерывный intp-массив 18960 номеров областей.

    Returns:
        tuple: параметры (alpha, beta) формы (16, 2) и нормированные степени.
    """
    cdef cnp.ndarray logs_array = np.empty(18960, dtype=np.float64)
    cdef cnp.ndarray parameters_array = np.empty((16, 2), dtype=np.float64)
    cdef cnp.ndarray normalized_array = np.empty(18960, dtype=np.float64)
    cdef const double[::1] source = magnitudes
    cdef const cnp.intp_t[::1] labels = zones
    cdef double[::1] logs = logs_array
    cdef double[:, ::1] parameters = parameters_array
    cdef double[::1] normalized = normalized_array
    cdef int status
    with nogil:
        status = dft_fit_core(source, labels, logs, parameters, normalized)
    if status > 0:
        raise ValueError(f"DECODE_FAILURE: DFT region {status - 1} contains only zero magnitudes")
    if status < 0:
        raise ArithmeticError("NUMERIC_ERROR: nonfinite Weibull parameters or normalized magnitudes")
    return parameters_array, normalized_array


@cython.boundscheck(False)
@cython.wraparound(False)
cdef double dft_render_pixels(const cnp.uint8_t[:, ::1] image, const double[:, ::1] restored,
                              const double[:, ::1] mask, cnp.uint8_t[:, ::1] result,
                              int* clipped, double scale=1.0) noexcept nogil:
    """
    Смешивает возмущение с маской и округляет ограниченные пиксели половинами вверх.

    Args:
        image: исходный контейнер (512, 512), uint8.
        restored: вещественная часть IFFT формы (512, 512).
        mask: пространственная маска той же формы.
        result: выходной буфер uint8.
        clipped: выходное число отсчётов до округления вне [0, 255].
        scale: множитель пространственного возмущения для калибровки PSNR.

    Returns:
        double: сумма квадратов ошибки сохранённого контейнера.
    """
    cdef int y, x
    cdef double value, difference, sse = 0.0
    clipped[0] = 0
    for y in range(512):
        for x in range(512):
            value = image[y, x] + scale * mask[y, x] * (restored[y, x] - image[y, x])
            if value < 0.0:
                value = 0.0
                clipped[0] += 1
            elif value > 255.0:
                value = 255.0
                clipped[0] += 1
            result[y, x] = <cnp.uint8_t>floor(value + 0.5)
            difference = <double>result[y, x] - image[y, x]
            sse += difference * difference
    return sse
