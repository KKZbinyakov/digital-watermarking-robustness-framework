cimport numpy as cnp


cdef cnp.ndarray validate_ycbcr_image(object image)


ctypedef double DBlock[8][8]
cdef void init_dct_matrix()
cdef void apply_dct_8x8(const double block_img[8][8], double block_dct[8][8]) noexcept nogil
cdef void apply_idct_8x8(const double block_dct[8][8], double block_img[8][8]) noexcept nogil


cdef void apply_haar_dwt(double[:, ::1] coeffs, double[:, ::1] scratch, int levels) noexcept nogil
cdef void apply_haar_idwt(double[:, ::1] coeffs, double[:, ::1] scratch, int levels) noexcept nogil


ctypedef double dwt_vector[32]

ctypedef bint (*dwt_embed_core_callback)(const double[:, ::1] unit, const double[:, ::1] tangent,
                               const double[:, ::1] stats, const cnp.intp_t[::1] permutation,
                               const double[::1] eta, const cnp.uint8_t[::1] bits,
                               int h, double[:, ::1] targets) noexcept nogil

cdef cnp.ndarray dwt_validate_image(object image, bint embedding)
cdef cnp.ndarray dwt_validate_bits(object watermark)
cdef object dwt_key_material(object key)
cdef void dwt_prepare_core(const double[:, ::1] coeffs, const cnp.intp_t[::1] permutation,
                            const double[:, ::1] reference, double[:, ::1] unit,
                            double[:, ::1] tangent, double[:, ::1] stats,
                            cnp.uint8_t[::1] flags) noexcept nogil
cdef object dwt_render(cnp.ndarray coefficients, const double[:, ::1] targets)
cdef object dwt_calibrate(cnp.ndarray image, cnp.ndarray coefficients,
                           const double[:, ::1] unit, const double[:, ::1] tangent,
                           const double[:, ::1] stats, const cnp.intp_t[::1] permutation,
                           const double[::1] eta, const cnp.uint8_t[::1] bits,
                           double[:, ::1] targets, dwt_embed_core_callback embed_core)

cdef object dwt_integer(object name, object value, object lower, object upper)
cdef double dwt_quantize(double value, double delta, double dither, int bit) noexcept nogil
cdef int dwt_prepare_vector(const double x[32], const double u[32],
                             double unit[32], double tangent[32], double stats[4]) noexcept nogil
cdef bint dwt_embed_vector(const double unit[32], const double tangent[32],
                            const double stats[4], int bit, double delta,
                            double dither, double output[32]) noexcept nogil
cdef int dwt_decode_vector(const double x[32], const double u[32], double delta,
                             double dither, int* erased, int* ambiguous,
                             double* margin) noexcept nogil
cdef void dwt_merge_bands(double[:, ::1] coeffs, const double[:, ::1] targets) noexcept nogil
cdef void dwt_round_pixels(const double[:, ::1] source, double[:, ::1] output) noexcept nogil
cdef void dwt_rounding_cost(const double[:, ::1] source,
                             cnp.uint32_t[:, :, ::1] costs) noexcept nogil
cdef long long dwt_rounding_sse(const double[:, ::1] coeffs,
                                 const double[:, ::1] targets,
                                 const cnp.uint32_t[:, :, ::1] costs,
                                 bint* near_half) noexcept nogil


cdef cnp.ndarray contourlet_validate_image(object image)
cdef cnp.ndarray contourlet_luma(object image)
cdef cnp.ndarray contourlet_merge_luma(object original, object marked_luma)
cdef cnp.ndarray contourlet_validate_bits(object watermark)
cdef double contourlet_validate_a3(object value)
cdef object contourlet_select_blocks(object luma, Py_ssize_t count)
cdef object contourlet_decompose(object block)
cdef cnp.ndarray contourlet_reconstruct(object coefficients)
cdef int contourlet_select_subband(object directions)
cdef object contourlet_fit_ggd(object coefficients)
cdef object contourlet_strength(object coefficients, double a3, int bit)
cdef int contourlet_detect(object coefficients, double beta, double sigma_x,
                           double a3, double noise_std, double decision_threshold,
                           double coefficient_llr_clip)


cdef cnp.ndarray dft_validate_image(object image)
cdef cnp.ndarray dft_validate_bits(object watermark)
cdef bytes dft_validate_key(object key)
cdef double dft_validate_strength(object value)
cdef object dft_layout()
cdef object dft_key_material(bytes key)
cdef bint dft_build_mask(const cnp.uint8_t[:, ::1] image, double[:, ::1] mask) noexcept nogil
cdef object dft_fit_weibull(cnp.ndarray magnitudes, cnp.ndarray zones)
cdef double dft_render_pixels(const cnp.uint8_t[:, ::1] image, const double[:, ::1] restored,
                              const double[:, ::1] mask, cnp.uint8_t[:, ::1] result,
                              int* clipped, double scale=*) noexcept nogil
