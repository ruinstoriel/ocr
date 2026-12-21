import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from rapidocr import ModelType, OCRVersion, RapidOCR,LangRec
from rapidocr.utils.output import RapidOCROutput

from .region_detection import find_image_region


def create_ocr() -> RapidOCR:
    return RapidOCR(
        params={
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.lang_type": LangRec.EN,
        }
    )


def _prepare_image(
    image: np.ndarray,
    *,
    enhance: bool = False,
    scale_override: int | None = None,
    interpolation: int | None = None,
) -> tuple[np.ndarray, int, int, int]:
    bounds = find_image_region(image)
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
    if enhance:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, image = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
    if scale > 1:
        if enhance or interpolation is None:
            interpolation = cv2.INTER_NEAREST
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=interpolation
        )
    return image, x0, y0, scale


def _mean_confidence(detections: list) -> float:
    if not detections:
        return 0.0
    return sum(float(detection[2]) for detection in detections) / len(detections)


def _run_ocr(
    image: np.ndarray,
    ocr: RapidOCR,
    *,
    debug: bool = False,
    debug_label: str = "primary",
) -> list:
    if debug:
        ocr.update_params(use_cls=False)
        original_image = ocr.load_img(image)
        prepared_image, op_record = ocr.preprocess_img(original_image)
        det_result, cls_result, rec_result, cropped_images = ocr.run_ocr_steps(
            prepared_image, op_record
        )
        raw_results = {
            "variant": debug_label,
            "det": {
                "boxes": (
                    det_result.boxes.tolist()
                    if det_result.boxes is not None
                    else None
                ),
                "scores": (
                    [float(score) for score in det_result.scores]
                    if det_result.scores is not None
                    else None
                ),
                "elapsed": det_result.elapse,
            },
            "rec": {
                "texts": list(rec_result.txts) if rec_result.txts is not None else None,
                "scores": (
                    [float(score) for score in rec_result.scores]
                    if rec_result.txts is not None
                    else None
                ),
                "elapsed": rec_result.elapse,
            },
        }
        print(json.dumps(raw_results, ensure_ascii=False, indent=2), file=sys.stderr)
        output = ocr.build_final_output(
            original_image,
            det_result,
            cls_result,
            rec_result,
            cropped_images,
            op_record,
        )
    else:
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
    image: np.ndarray, ocr: RapidOCR, *, debug: bool = False
) -> tuple[list[dict[str, object]], np.ndarray]:
    processed_image, offset_x, offset_y, scale = _prepare_image(
        image,
        enhance=True,
    )
    result = _run_ocr(processed_image, ocr, debug=debug)
    if _mean_confidence(result or []) < 0.9:
        enlarged_image, _, _, enlarged_scale = _prepare_image(
            image,
            enhance=True,
            scale_override=3,
            interpolation=cv2.INTER_LANCZOS4,
        )
        enlarged_result = _run_ocr(
            enlarged_image, ocr, debug=debug, debug_label="enlarged"
        )
        if _mean_confidence(enlarged_result or []) > _mean_confidence(result or []):
            result = enlarged_result
            processed_image = enlarged_image
            scale = enlarged_scale
        if any("!" in str(detection[1]) for detection in result or []):
            result = _merge_punctuation_hypotheses(
                result or [], enlarged_result or [], scale, enlarged_scale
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
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print raw detector and recognizer results to stderr",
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
    detections, processed_image = recognize_image(image, ocr, debug=args.debug)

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
