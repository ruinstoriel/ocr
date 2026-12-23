"""OpenCV-based horizontal text-line cropping."""

from collections import Counter

import cv2
import numpy as np


def binarize_for_ocr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("image must be a grayscale or BGR image")

    if gray.size == 0:
        return gray

    border = np.concatenate(
        (
            gray[0, :],
            gray[-1, :],
            gray[:, 0],
            gray[:, -1],
        )
    )
    if np.median(border) >= 127:
        gray = cv2.bitwise_not(gray)
    return cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)[1]


def stroke_width(band: np.ndarray) -> int:
    runs: list[int] = []
    for y in range(0, band.shape[0], 3):
        row = band[y]
        if not row.any():
            continue
        value, length = bool(row[0]), 0
        for pixel in row:
            if bool(pixel) == value:
                length += 1
            else:
                if value:
                    runs.append(length)
                value, length = bool(pixel), 1
        if value:
            runs.append(length)
    if not runs:
        return 0
    return Counter(runs).most_common(1)[0][0]


def normalize_band(crop: np.ndarray, target_stroke: int = 4) -> np.ndarray:
    height = crop.shape[0]
    width = stroke_width(crop)
    scale = None
    if height > 40 and width:
        scale = target_stroke / width
    elif height > 40:
        scale = 32.0 / height
    elif width >= 8:
        scale = target_stroke / width
    if scale is None or abs(scale - 1.0) < 0.05:
        return crop

    new_height = max(1, round(crop.shape[0] * scale))
    new_width = max(4, round(crop.shape[1] * scale))
    resized = cv2.resize(
        crop, (new_width, new_height), interpolation=cv2.INTER_LINEAR
    )
    return np.where(resized >= 128, 255, 0).astype(np.uint8)


def crop_text_lines(
    image: np.ndarray, *, min_line_height: int = 2, padding: int = 2
) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    mask = binarize_for_ocr(image)
    height, width = mask.shape
    if height == 0 or width == 0:
        return []

    row_counts = np.count_nonzero(mask, axis=1)
    active_rows = (row_counts > max(2, int(width * 0.005))) & (
        row_counts < width * 0.7
    )
    active_indices = np.flatnonzero(active_rows)
    if active_indices.size == 0:
        return []

    groups: list[tuple[int, int]] = []
    start = previous = int(active_indices[0])
    max_gap = max(2, int(height * 0.005))
    for row in active_indices[1:]:
        row = int(row)
        if row - previous > max_gap + 1:
            groups.append((start, previous + 1))
            start = row
        previous = row
    groups.append((start, previous + 1))

    lines = []
    for top, bottom in groups:
        if bottom - top < min_line_height:
            continue
        crop_top = max(0, top - padding)
        crop_bottom = min(height, bottom + padding)
        lines.append(
            (
                image[crop_top:crop_bottom, :],
                (0, crop_top, width, crop_bottom),
            )
        )
    return lines
