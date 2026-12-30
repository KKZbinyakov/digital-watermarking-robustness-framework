"""Akhaee et al., IEEE TIP 19(4), 2010: semi-blind Contourlet watermarking.

One bit is embedded in the highest-energy finest-scale direction of each
high-entropy 16x16 block. By default embedding returns the marked image and
the required side information as a pair. With return_details=True it returns
a pipeline-compatible mapping with both values.
The paper does not specify the goal-attainment weights or the
quantizers for its key, so a3 is explicit and the key retains full precision.
The key also stores three direction bits per block: the paper omits these,
but selecting the maximum-energy direction again after embedding can switch
subbands and cause clean extraction errors. A key without this field uses the
paper's reselection rule.

The default detector caps the fitted GGD shape at 2.0. This stabilizes its
short 32-coefficient subbands; pass beta_cap=None to use the paper's raw
estimate. A nonzero decision_threshold is an optional calibration beyond the
paper's equal-prior ML decision. noise_std is the standard deviation in the
selected directional subband, either one scalar or one value per marked block.
coefficient_llr_clip optionally bounds each coefficient's log-likelihood
contribution; this is a validated experimental variant, not in the paper.
coefficient_gain optionally divides observed subband coefficients by a positive
per-block JPEG attenuation estimate before the paper's ML detector. This
channel equalization is an experimental extension; its default is 1.0.
"""

import operator

import numpy as np
cimport numpy as cnp

from dwarf.core.embedding_orchestrator.embedding_core import Ready_Frequency_Embeddings
from dwarf.ready_solutions.utils.embedding_utils_pyx cimport (
    contourlet_validate_image, contourlet_luma, contourlet_merge_luma,
    contourlet_validate_bits, contourlet_validate_a3, contourlet_select_blocks,
    contourlet_decompose, contourlet_reconstruct, contourlet_select_subband,
    contourlet_fit_ggd, contourlet_strength, contourlet_detect,
)

cnp.import_array()

_PIPELINE_CONTEXT = {
    "original_image", "watermark", "watermark_bits", "original_watermark", "original_bits",
    "num_bits", "embedded_image", "attacked_image", "distorted_image",
    "output_image", "extracted_watermark", "extracted_bits",
}


cdef object _embed_core(cnp.ndarray luma, const cnp.uint8_t[::1] watermark,
                        object positions, double a3):
    """Equations (12)-(15), with GGD statistics measured before modification."""
    cdef cnp.ndarray result = luma.copy()
    cdef cnp.ndarray betas = np.empty(watermark.shape[0], dtype=np.float64)
    cdef cnp.ndarray sigmas = np.empty(watermark.shape[0], dtype=np.float64)
    cdef cnp.ndarray directions = np.empty(watermark.shape[0], dtype=np.uint8)
    cdef Py_ssize_t j, top, left, blocks_w = luma.shape[1] // 16
    cdef int direction
    cdef object coefficients, band, restored, parameters

    for j in range(watermark.shape[0]):
        top = (positions[j] // blocks_w) * 16
        left = (positions[j] % blocks_w) * 16
        coefficients = contourlet_decompose(luma[top:top + 16, left:left + 16])
        direction = contourlet_select_subband(coefficients[3])
        directions[j] = direction
        band = coefficients[3][direction]
        parameters = contourlet_fit_ggd(band)
        betas[j], sigmas[j] = parameters
        coefficients[3][direction] = contourlet_strength(band, a3, watermark[j])
        restored = contourlet_reconstruct(coefficients)
        result[top:top + 16, left:left + 16] = restored

    return result, betas, sigmas, directions


cdef cnp.ndarray _extract_core(cnp.ndarray luma, object positions, object saved_directions,
                                const double[::1] betas, const double[::1] sigmas,
                                const double[::1] noise_stds, const double[::1] coefficient_gains,
                                double a3, double beta_cap, double decision_threshold,
                                double coefficient_llr_clip):
    """Equations (20)-(22): one ML decision per selected block."""
    cdef cnp.ndarray extracted = np.empty(len(positions), dtype=np.int8)
    cdef Py_ssize_t j, top, left, blocks_w = luma.shape[1] // 16
    cdef int direction
    cdef double beta
    cdef object coefficients, band

    for j in range(len(positions)):
        top = (positions[j] // blocks_w) * 16
        left = (positions[j] % blocks_w) * 16
        coefficients = contourlet_decompose(luma[top:top + 16, left:left + 16])
        direction = (int(saved_directions[j]) if saved_directions is not None
                     else contourlet_select_subband(coefficients[3]))
        beta = min(betas[j], beta_cap)
        band = coefficients[3][direction]
        if coefficient_gains[j] != 1.0:
            band = band / coefficient_gains[j]
        extracted[j] = contourlet_detect(band, beta, sigmas[j], a3, noise_stds[j],
                                         decision_threshold, coefficient_llr_clip)
    return extracted


class Contourlet(Ready_Frequency_Embeddings):
    @staticmethod
    def embedding(**args):
        defaults = {"input_image": None, "watermark_bits": None, "a3": 1.6,
                    "return_details": False}
        unknown = set(args) - defaults.keys() - _PIPELINE_CONTEXT
        if unknown:
            raise TypeError(f"Unknown Akhaee Contourlet embedding parameters: {sorted(unknown)}")
        args = {**defaults, **args}
        if not isinstance(args["return_details"], (bool, np.bool_)):
            raise TypeError("return_details must be bool")

        cdef cnp.ndarray image = contourlet_validate_image(args["input_image"])
        cdef cnp.ndarray bits = contourlet_validate_bits(args["watermark_bits"])
        cdef double a3 = contourlet_validate_a3(args["a3"])
        cdef cnp.ndarray luma = contourlet_luma(image)
        cdef Py_ssize_t capacity = (luma.shape[0] // 16) * (luma.shape[1] // 16)
        if bits.size > capacity:
            raise ValueError(f"Not enough capacity: requested {bits.size} bits, available {capacity}")

        positions = contourlet_select_blocks(luma, bits.size)
        cdef const cnp.uint8_t[::1] watermark = bits
        marked_luma, betas, sigmas, directions = _embed_core(luma, watermark, positions, a3)
        mask = np.zeros(capacity, dtype=np.uint8)
        mask[positions] = 1
        side_info = {
            "method": "Akhaee2010SemiBlind",
            "image_shape": (int(image.shape[0]), int(image.shape[1])),
            "block_size": 16,
            "block_mask": mask,
            "beta": betas,
            "sigma_x": sigmas,
            "directions": directions,
            "a3": a3,
        }
        marked = contourlet_merge_luma(image, marked_luma)
        if args["return_details"]:
            return {"embedded_image": marked, "side_info": side_info}
        return marked, side_info

    @staticmethod
    def extraction(**args):
        defaults = {"input_image": None, "side_info": None, "num_bits": None,
                    "noise_std": 0.0, "beta_cap": 2.0, "decision_threshold": 0.0,
                    "coefficient_llr_clip": None, "coefficient_gain": 1.0}
        unknown = set(args) - defaults.keys() - _PIPELINE_CONTEXT
        if unknown:
            raise TypeError(f"Unknown Akhaee Contourlet extraction parameters: {sorted(unknown)}")
        args = {**defaults, **args}

        cdef cnp.ndarray image = contourlet_validate_image(args["input_image"])
        key = args["side_info"]
        if not isinstance(key, dict) or key.get("method") != "Akhaee2010SemiBlind":
            raise ValueError("side_info must be an Akhaee2010SemiBlind key")
        if tuple(key.get("image_shape", ())) != (int(image.shape[0]), int(image.shape[1])):
            raise ValueError("side_info image_shape does not match input_image")
        if key.get("block_size") != 16:
            raise ValueError("side_info block_size must be 16")
        capacity = (image.shape[0] // 16) * (image.shape[1] // 16)
        mask = np.asarray(key.get("block_mask"))
        if mask.shape != (capacity,) or mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 1)):
            raise ValueError("side_info block_mask is invalid")
        positions = np.flatnonzero(mask)
        if positions.size == 0:
            raise ValueError("side_info selects no blocks")
        for field in ("beta", "sigma_x"):
            values = np.asarray(key.get(field))
            if values.shape != (positions.size,) or values.dtype != np.float64:
                raise ValueError(f"side_info {field} must be a float64 vector of selected-block length")
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(f"side_info {field} must be finite and positive")
        saved_directions = key.get("directions")
        if saved_directions is not None:
            saved_directions = np.asarray(saved_directions)
            if (saved_directions.shape != (positions.size,) or saved_directions.dtype != np.uint8
                    or np.any(saved_directions > 7)):
                raise ValueError("side_info directions must contain one index in [0, 7] per block")
        if args["num_bits"] is not None:
            value = args["num_bits"]
            if isinstance(value, (bool, np.bool_)):
                raise TypeError("num_bits must be an integer")
            try:
                value = operator.index(value)
            except TypeError:
                raise TypeError("num_bits must be an integer") from None
            if value != positions.size:
                raise ValueError(f"num_bits={value} differs from side_info count={positions.size}")
        cdef double a3 = contourlet_validate_a3(key.get("a3"))
        cdef cnp.ndarray noise_stds
        try:
            noise_stds = np.asarray(args["noise_std"], dtype=np.float64)
        except (TypeError, ValueError):
            raise TypeError("noise_std must be a nonnegative scalar or one value per selected block") from None
        if noise_stds.ndim == 0:
            noise_stds = np.full(positions.size, float(noise_stds), dtype=np.float64)
        elif noise_stds.ndim == 1 and noise_stds.shape[0] == positions.size:
            noise_stds = np.ascontiguousarray(noise_stds)
        else:
            raise ValueError("noise_std must be a scalar or a vector of selected-block length")
        if not np.all(np.isfinite(noise_stds)) or np.any(noise_stds < 0):
            raise ValueError("noise_std values must be finite and nonnegative")
        cdef cnp.ndarray coefficient_gains
        try:
            coefficient_gains = np.asarray(args["coefficient_gain"], dtype=np.float64)
        except (TypeError, ValueError):
            raise TypeError("coefficient_gain must be a positive scalar or one value per selected block") from None
        if coefficient_gains.ndim == 0:
            coefficient_gains = np.full(positions.size, float(coefficient_gains), dtype=np.float64)
        elif coefficient_gains.ndim == 1 and coefficient_gains.shape[0] == positions.size:
            coefficient_gains = np.ascontiguousarray(coefficient_gains)
        else:
            raise ValueError("coefficient_gain must be a scalar or a vector of selected-block length")
        if not np.all(np.isfinite(coefficient_gains)) or np.any(coefficient_gains <= 0):
            raise ValueError("coefficient_gain values must be finite and positive")
        cdef double beta_cap
        if args["beta_cap"] is None:
            beta_cap = float("inf")
        else:
            try:
                beta_cap = float(args["beta_cap"])
            except (TypeError, ValueError):
                raise TypeError("beta_cap must be None or a finite positive number") from None
            if not np.isfinite(beta_cap) or beta_cap <= 0:
                raise ValueError("beta_cap must be None or a finite positive number")
        cdef double decision_threshold
        try:
            decision_threshold = float(args["decision_threshold"])
        except (TypeError, ValueError):
            raise TypeError("decision_threshold must be a finite number") from None
        if not np.isfinite(decision_threshold):
            raise ValueError("decision_threshold must be a finite number")
        cdef double coefficient_llr_clip
        if args["coefficient_llr_clip"] is None:
            coefficient_llr_clip = float("inf")
        else:
            try:
                coefficient_llr_clip = float(args["coefficient_llr_clip"])
            except (TypeError, ValueError):
                raise TypeError("coefficient_llr_clip must be None or a finite positive number") from None
            if not np.isfinite(coefficient_llr_clip) or coefficient_llr_clip <= 0:
                raise ValueError("coefficient_llr_clip must be None or a finite positive number")
        cdef cnp.ndarray betas = np.ascontiguousarray(key["beta"])
        cdef cnp.ndarray sigmas = np.ascontiguousarray(key["sigma_x"])
        cdef const double[::1] beta_view = betas
        cdef const double[::1] sigma_view = sigmas
        cdef const double[::1] noise_view = noise_stds
        cdef const double[::1] gain_view = coefficient_gains
        return _extract_core(contourlet_luma(image), positions, saved_directions, beta_view, sigma_view,
                             noise_view, gain_view, a3, beta_cap, decision_threshold,
                             coefficient_llr_clip)
