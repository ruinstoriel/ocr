import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from rapidocr import ModelType, OCRVersion, RapidOCR
from rapidocr.utils.output import RapidOCROutput


def create_ocr() -> RapidOCR:
    return RapidOCR(
        params={
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": ModelType.MEDIUM,
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": ModelType.MEDIUM,
        }
    )


def _find_dialogue_panel(image: np.ndarray) -> tuple[int, int, int, int] | None:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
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

    horizontal_lines: list[int] = []
    for line in lines:
        x0, y0, x1, y1 = map(int, line.ravel())
        if abs(y1 - y0) <= 3 and abs(x1 - x0) >= width * 0.6:
            horizontal_lines.append((y0 + y1) // 2)
    if len(horizontal_lines) < 2:
        return None

    grouped_lines: list[int] = []
    for y in sorted(horizontal_lines):
        if grouped_lines and y - grouped_lines[-1] <= 3:
            grouped_lines[-1] = (grouped_lines[-1] + y) // 2
        else:
            grouped_lines.append(y)

    max_gap = min(160, max(60, height // 3))
    candidates: list[tuple[int, int, int, int]] = []
    for index, top in enumerate(grouped_lines):
        for bottom in grouped_lines[index + 1 :]:
            gap = bottom - top
            if gap < 30 or gap > max_gap:
                continue

            interior = gray[top + 4 : bottom - 3, 2 : width - 2]
            component_count = 0
            for lower, upper in ((170, 255), (0, 60)):
                mask = cv2.inRange(interior, lower, upper)
                count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
                component_count = max(
                    component_count,
                    sum(
                        1
                        for component in stats[1:count]
                        if component[cv2.CC_STAT_AREA] >= 2
                        and component[cv2.CC_STAT_WIDTH] <= max(100, width // 4)
                        and component[cv2.CC_STAT_HEIGHT] <= max(40, height // 3)
                    ),
                )
            if component_count >= 5:
                candidates.append((gap, component_count, top, bottom))

    if not candidates:
        return None
    _, _, top, bottom = max(candidates)
    top = 0 if top <= 5 else top - 2
    return 0, top, width, min(height, bottom + 2)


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
    image: np.ndarray,
    *,
    enhance: bool = False,
    scale_override: int | None = None,
    interpolation: int | None = None,
) -> tuple[np.ndarray, int, int, int]:
    bounds = _find_dialogue_panel(image) or _find_text_bounds(image)
    if bounds is None:
        bounds = (0, 0, image.shape[1], image.shape[0])

    x0, y0, x1, y1 = bounds

    image = image[y0:y1, x0:x1]
    panel_height = y1 - y0
    if panel_height < 100 and x1 - x0 < 800:
        scale = 4
    else:
        scale = 2 if max(x1 - x0, y1 - y0) < 1200 else 1
    if scale_override is not None:
        scale = scale_override
    if scale > 1:
        if interpolation is None:
            interpolation = cv2.INTER_CUBIC if enhance else cv2.INTER_NEAREST
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=interpolation
        )
    if enhance:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, image = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image, x0, y0, scale


def _mean_confidence(detections: list) -> float:
    if not detections:
        return 0.0
    return sum(float(detection[2]) for detection in detections) / len(detections)


def _run_ocr(image: np.ndarray, ocr: RapidOCR) -> list:
    output = ocr(image, use_cls=False)
    if not isinstance(output, RapidOCROutput):
        raise RuntimeError("RapidOCR did not return text detection and recognition")
    if output.boxes is None or output.txts is None or output.scores is None:
        return []
    return [
        [box.tolist(), text, float(score)]
        for box, text, score in zip(output.boxes, output.txts, output.scores)
    ]


def _merge_punctuation_hypotheses(
    primary: list, alternate: list, primary_scale: int, alternate_scale: int
) -> list:
    merged = []
    for detection in primary:
        points = detection[0]
        if not points:
            merged.append(detection)
            continue
        primary_y = [point[1] / primary_scale for point in points]
        primary_center = (min(primary_y) + max(primary_y)) / 2
        matches = []
        for candidate in alternate:
            candidate_points = candidate[0]
            if not candidate_points:
                continue
            candidate_y = [point[1] / alternate_scale for point in candidate_points]
            candidate_center = (min(candidate_y) + max(candidate_y)) / 2
            matches.append((abs(primary_center - candidate_center), candidate))
        if not matches:
            merged.append(detection)
            continue

        distance, candidate = min(matches, key=lambda match: match[0])
        if (
            distance > 4
            or abs(float(detection[2]) - float(candidate[2])) > 0.03
        ):
            merged.append(detection)
            continue

        primary_tokens = str(detection[1]).split()
        alternate_tokens = str(candidate[1]).split()
        if len(primary_tokens) != len(alternate_tokens):
            merged.append(detection)
            continue

        tokens = []
        for primary_token, alternate_token in zip(primary_tokens, alternate_tokens):
            primary_core = "".join(
                character.casefold()
                for character in primary_token
                if character.isalnum()
            )
            alternate_core = "".join(
                character.casefold()
                for character in alternate_token
                if character.isalnum()
            )
            primary_punctuation = "".join(
                character for character in primary_token if not character.isalnum()
            )
            alternate_punctuation = "".join(
                character for character in alternate_token if not character.isalnum()
            )
            if (
                primary_core
                and primary_core == alternate_core
                and primary_punctuation != alternate_punctuation
            ):
                tokens.append(alternate_token)
            else:
                tokens.append(primary_token)

        merged_detection = list(detection)
        merged_detection[1] = " ".join(tokens)
        merged.append(merged_detection)
    return merged


def recognize_image(
    image: np.ndarray, ocr: RapidOCR
) -> tuple[list[dict[str, object]], np.ndarray]:
    processed_image, offset_x, offset_y, scale = _prepare_image(image)
    result = _run_ocr(processed_image, ocr)
    if _mean_confidence(result or []) < 0.9:
        enhanced_image, _, _, _ = _prepare_image(image, enhance=True)
        enhanced_result = _run_ocr(enhanced_image, ocr)
        if _mean_confidence(enhanced_result or []) > _mean_confidence(result or []):
            result = enhanced_result
            processed_image = enhanced_image
            if any("!" in str(detection[1]) for detection in result or []):
                alternate_image, _, _, alternate_scale = _prepare_image(
                    image,
                    scale_override=3,
                    interpolation=cv2.INTER_LANCZOS4,
                )
                alternate_result = _run_ocr(alternate_image, ocr)
                result = _merge_punctuation_hypotheses(
                    result or [], alternate_result or [], scale, alternate_scale
                )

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
    ocr = create_ocr()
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
