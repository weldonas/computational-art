import numpy as np


def quantize(image, levels: int):
    np_image = image.astype(np.uint16)
    flat = ((np_image * levels) // 256).flatten()

    # Rank-based equalization: assign states so each appears equally often
    sorted_indices = np.argsort(flat, stable=True)
    equalized = np.empty_like(flat)
    equalized[sorted_indices] = np.arange(len(flat)) * levels // len(flat)

    return equalized.reshape(np_image.shape)


def render_quantized(ary, levels: int):
    ary = ary.astype(np.uint16)
    quantized = ((2 * ary + 1) * 256) // (2 * levels)
    return quantized.astype(np.uint8)
