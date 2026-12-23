import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .line_cropping import (
    binarize_for_ocr,
    crop_text_lines,
    normalize_band,
)
from .onnx_recognizer import ONNXRecognizer
from .region_detection import find_image_region


def create_ocr() -> ONNXRecognizer:
    return ONNXRecognizer()


def _prepare_region(
    image: np.ndarray,
) -> tuple[np.ndarray, int, int, int]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    is_preprocessed = bool(
        np.all((gray == 0) | (gray == 255)) and np.median(border) < 127
    )
    bounds = None if is_preprocessed else find_image_region(image)
    if bounds is None:
        offset_x, offset_y = 0, 0
        region = image
    else:
        left, top, right, bottom = bounds
        margin = (bottom - top) // 20
        offset_x, offset_y = left, top + margin
        region = image[offset_y : bottom - margin, left:right]
    scale = 1 if is_preprocessed else 4
    if scale > 1:
        region = cv2.resize(
            region, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
        )
    return region, offset_x, offset_y, scale


def recognize_image(
    image: np.ndarray, ocr: ONNXRecognizer
) -> tuple[list[dict[str, object]], np.ndarray, list[np.ndarray]]:
    region, offset_x, offset_y, scale = _prepare_region(image)
    lines = crop_text_lines(region, min_line_height=8)
    line_images = [
        normalize_band(binarize_for_ocr(line_image)) for line_image, _ in lines
    ]
    prepared_lines = ocr.prepare_lines(line_images)
    recognized_lines = ocr.recognize_prepared(prepared_lines)
    detections = []
    for (_, (left, top, right, bottom)), (text, confidence) in zip(
        lines, recognized_lines
    ):
        detections.append(
            {
                "box": [
                    [left / scale + offset_x, top / scale + offset_y],
                    [right / scale + offset_x, top / scale + offset_y],
                    [right / scale + offset_x, bottom / scale + offset_y],
                    [left / scale + offset_x, bottom / scale + offset_y],
                ],
                "text": text,
                "confidence": confidence,
            }
        )
    processed_image = binarize_for_ocr(region)
    return detections, processed_image, line_images


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognize text in an image using ONNX Runtime."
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
        help="Save the binarized full text-bounds region",
    )
    parser.add_argument(
        "--save-crops",
        type=Path,
        metavar="DIR",
        help="Save normalized binary line crops as line_1.png, line_2.png, etc.",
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
    detections, processed_image, line_images = recognize_image(image, ocr)

    if args.save_preprocessed:
        if args.save_preprocessed.resolve() == args.image.resolve():
            parser.error("preprocessed image path must differ from the input image")
        if not cv2.imwrite(str(args.save_preprocessed), processed_image):
            parser.error(f"could not save preprocessed image: {args.save_preprocessed}")

    if args.save_crops:
        try:
            args.save_crops.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parser.error(f"could not create crop output directory: {error}")
        for index, line_image in enumerate(line_images, start=1):
            crop_path = args.save_crops / f"line_{index}.png"
            if not cv2.imwrite(str(crop_path), line_image):
                parser.error(f"could not save cropped line: {crop_path}")
            print(f"[{index}] {crop_path}", file=sys.stderr)

    if args.json:
        print(json.dumps(detections, ensure_ascii=False))
    else:
        for detection in detections:
            print(detection["text"])

    return 0
