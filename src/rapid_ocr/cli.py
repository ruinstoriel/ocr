import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


def _detection_bounds(detection: list) -> tuple[float, float, float, float] | None:
    points = detection[0]
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _boxes_are_near(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    x0, y0, x1, y1 = first
    other_x0, other_y0, other_x1, other_y1 = second
    first_height = max(1.0, y1 - y0)
    second_height = max(1.0, other_y1 - other_y0)
    horizontal_overlap = max(0.0, min(x1, other_x1) - max(x0, other_x0))
    vertical_overlap = max(0.0, min(y1, other_y1) - max(y0, other_y0))
    horizontal_gap = max(0.0, max(x0, other_x0) - min(x1, other_x1))
    vertical_gap = max(0.0, max(y0, other_y0) - min(y1, other_y1))

    same_line = (
        vertical_overlap >= 0.3 * min(first_height, second_height)
        and horizontal_gap <= 2 * max(first_height, second_height)
    )
    adjacent_lines = (
        vertical_gap <= 2 * max(first_height, second_height)
        and horizontal_overlap >= 0.2 * min(x1 - x0, other_x1 - other_x0)
    )
    return same_line or adjacent_lines


def _find_text_cluster(
    detections: list,
) -> tuple[tuple[int, int, int, int], float] | None:
    entries = [
        (detection, bounds)
        for detection in detections
        if (bounds := _detection_bounds(detection)) is not None
    ]
    remaining = set(range(len(entries)))
    clusters: list[list[int]] = []
    while remaining:
        cluster = [remaining.pop()]
        stack = cluster.copy()
        while stack:
            current = stack.pop()
            neighbors = [
                index
                for index in remaining
                if _boxes_are_near(entries[current][1], entries[index][1])
            ]
            for index in neighbors:
                remaining.remove(index)
                cluster.append(index)
                stack.append(index)
        if len(cluster) >= 2:
            clusters.append(cluster)

    if not clusters:
        return None

    def score(cluster: list[int]) -> float:
        return sum(
            max(1.0, (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]))
            * max(0.1, float(detection[2]))
            for detection, bounds in (entries[index] for index in cluster)
        )

    clusters.sort(key=score, reverse=True)
    if len(clusters) > 1 and score(clusters[0]) < 2 * score(clusters[1]):
        return None

    selected = [entries[index][1] for index in clusters[0]]
    bounds = (
        int(min(box[0] for box in selected)),
        int(min(box[1] for box in selected)),
        int(max(box[2] for box in selected)),
        int(max(box[3] for box in selected)),
    )
    median_height = float(np.median([box[3] - box[1] for box in selected]))
    return bounds, median_height


def _find_panel_bounds(
    image: np.ndarray,
    text_bounds: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    height, width = image.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(20, width // 4),
        minLineLength=max(20, int(width * 0.6)),
        maxLineGap=8,
    )
    if lines is None:
        return None

    horizontal_lines: list[tuple[int, int]] = []
    for line in lines:
        x0, y0, x1, y1 = map(int, line.ravel())
        if abs(y1 - y0) <= 3 and abs(x1 - x0) >= width * 0.6:
            horizontal_lines.append((min(y0, y1), max(y0, y1)))

    _, text_top, _, text_bottom = text_bounds
    max_gap = max(80, (text_bottom - text_top) * 4)
    above = [line for line in horizontal_lines if 0 < text_top - line[1] <= max_gap]
    below = [line for line in horizontal_lines if 0 <= line[0] - text_bottom <= max_gap]
    if not above or not below:
        return None

    nearest_above = max(line[1] for line in above)
    nearest_below = min(line[0] for line in below)
    top = min(line[0] for line in above if nearest_above - line[1] <= 5)
    bottom = nearest_below
    return 0, max(0, top - 2), width, min(height, bottom + 3)


def _find_text_bounds(image: np.ndarray) -> tuple[int, int, int, int] | None:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    candidates: list[tuple[int, int, int, int]] = []

    for threshold, invert in ((170, False), (200, False), (230, False), (60, True)):
        if invert:
            mask = cv2.inRange(gray, 0, threshold)
        else:
            mask = cv2.inRange(gray, threshold, 255)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        components = [
            stats[index]
            for index in range(1, count)
            if stats[index, cv2.CC_STAT_AREA] >= 2
            and stats[index, cv2.CC_STAT_WIDTH] <= max(100, width // 4)
            and stats[index, cv2.CC_STAT_HEIGHT] <= max(40, height // 3)
        ]
        if len(components) < 5:
            continue

        x0 = min(component[cv2.CC_STAT_LEFT] for component in components)
        y0 = min(component[cv2.CC_STAT_TOP] for component in components)
        x1 = max(
            component[cv2.CC_STAT_LEFT] + component[cv2.CC_STAT_WIDTH]
            for component in components
        )
        y1 = max(
            component[cv2.CC_STAT_TOP] + component[cv2.CC_STAT_HEIGHT]
            for component in components
        )
        candidates.append((x0, y0, x1, y1))

    if not candidates:
        return None

    bounds = min(
        candidates,
        key=lambda box: (box[2] - box[0]) * (box[3] - box[1]),
    )
    x0, y0, x1, y1 = bounds
    if (x1 - x0) * (y1 - y0) > width * height * 0.9:
        return None

    padding = 16
    return (
        max(0, x0 - padding),
        max(0, y0 - padding),
        min(width, x1 + padding),
        min(height, y1 + padding),
    )


def _prepare_image(
    image: np.ndarray, detections: list
) -> tuple[np.ndarray, int, int, int]:
    cluster = _find_text_cluster(detections)
    if cluster is not None:
        text_bounds, text_height = cluster
        bounds = _find_panel_bounds(image, text_bounds)
        if bounds is None:
            padding = 16
            x0, y0, x1, y1 = text_bounds
            bounds = (
                max(0, x0 - padding),
                max(0, y0 - padding),
                min(image.shape[1], x1 + padding),
                min(image.shape[0], y1 + padding),
            )
        scale = 4 if text_height < 12 else 2 if text_height < 24 else 1
    else:
        bounds = _find_text_bounds(image)
        if bounds is None:
            bounds = (0, 0, image.shape[1], image.shape[0])
        scale = 2 if max(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 1200 else 1

    x0, y0, x1, y1 = bounds

    image = image[y0:y1, x0:x1]
    if scale > 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
        )
    return image, x0, y0, scale


def recognize_image(
    image: np.ndarray, ocr: RapidOCR
) -> tuple[list[dict[str, object]], np.ndarray]:
    initial_result, _ = ocr(image, use_cls=False)
    processed_image, offset_x, offset_y, scale = _prepare_image(
        image, initial_result or []
    )
    result, _ = ocr(processed_image, use_cls=False)
    detections = [
        {
            "box": [
                [point[0] / scale + offset_x, point[1] / scale + offset_y]
                for point in detection[0]
            ],
            "text": str(detection[1]),
            "confidence": float(detection[2]),
        }
        for detection in result or []
    ]
    return detections, processed_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognize text in an image using RapidOCR and ONNX Runtime."
    )
    parser.add_argument("image", type=Path, help="Path to the input image")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output recognized text, confidence, and bounding boxes as JSON",
    )
    parser.add_argument(
        "--save-preprocessed",
        type=Path,
        metavar="PATH",
        help="Save the processed image that will be passed to OCR",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"image file does not exist: {args.image}")

    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"could not read image: {args.image}")
    ocr = RapidOCR()
    detections, processed_image = recognize_image(image, ocr)

    if args.save_preprocessed:
        if args.save_preprocessed.resolve() == args.image.resolve():
            parser.error("preprocessed image path must differ from the input image")
        if not cv2.imwrite(str(args.save_preprocessed), processed_image):
            parser.error(f"could not save preprocessed image: {args.save_preprocessed}")

    if args.json:
        print(json.dumps(detections, ensure_ascii=False))
    else:
        for detection in detections:
            print(detection["text"])

    return 0
