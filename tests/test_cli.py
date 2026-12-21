import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from rapid_ocr.cli import (
    _merge_punctuation_hypotheses,
    _prepare_image,
    _run_ocr,
    recognize_image,
)
from rapid_ocr.region_detection import find_dialogue_panel, find_image_region


class FakeOCR:
    def __init__(self, results: list[list]) -> None:
        self.results = iter(results)
        self.call_count = 0

    def __call__(self, _image: np.ndarray, *, use_cls: bool) -> RapidOCROutput:
        self.call_count += 1
        rows = next(self.results)
        return RapidOCROutput(
            boxes=np.array([row[0] for row in rows]) if rows else None,
            txts=tuple(row[1] for row in rows) if rows else None,
            scores=tuple(row[2] for row in rows) if rows else None,
        )


class RecognizeImageTests(unittest.TestCase):
    def test_debug_prints_raw_detector_and_recognizer_results(self) -> None:
        box = [[0, 0], [20, 0], [20, 10], [0, 10]]
        output = RapidOCROutput(
            boxes=np.array([box]),
            txts=("Queen",),
            scores=(0.9,),
        )
        ocr = SimpleNamespace(
            update_params=lambda **_kwargs: None,
            load_img=lambda image: image,
            preprocess_img=lambda image: (image, {}),
            run_ocr_steps=lambda _image, _record: (
                SimpleNamespace(boxes=np.array([box]), scores=[0.99], elapse=0.1),
                object(),
                SimpleNamespace(txts=("Gueen",), scores=[0.8], elapse=0.2),
                [],
            ),
            build_final_output=lambda *_args: output,
        )
        stderr = StringIO()

        with redirect_stderr(stderr):
            detections = _run_ocr(
                np.zeros((20, 20, 3), dtype=np.uint8), ocr, debug=True
            )

        debug_result = json.loads(stderr.getvalue())
        self.assertEqual(debug_result["det"]["boxes"], [box])
        self.assertEqual(debug_result["det"]["scores"], [0.99])
        self.assertEqual(debug_result["rec"]["texts"], ["Gueen"])
        self.assertEqual(debug_result["rec"]["scores"], [0.8])
        self.assertEqual(detections[0][1], "Queen")

    def test_binarization_uses_white_biased_fixed_threshold(self) -> None:
        with patch("rapid_ocr.cli.find_image_region", return_value=(0, 0, 32, 32)):
            brighter = np.full((32, 32, 3), 240, dtype=np.uint8)
            darker = np.full((32, 32, 3), 220, dtype=np.uint8)

            bright_result, _, _, _ = _prepare_image(brighter, enhance=True)
            dark_result, _, _, _ = _prepare_image(darker, enhance=True)

        self.assertTrue(np.all(bright_result == 255))
        self.assertTrue(np.all(dark_result == 0))

    def test_binarizes_before_upscaling_with_nearest_neighbor(self) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[15, 12] = 255

        with patch("rapid_ocr.cli.find_image_region", return_value=(0, 0, 32, 32)):
            processed, _, _, _ = _prepare_image(
                image,
                enhance=True,
                scale_override=4,
                interpolation=cv2.INTER_LANCZOS4,
            )

        self.assertEqual(set(np.unique(processed)), {0, 255})
        self.assertTrue(np.all(processed[60:64, 48:52] == 255))
        self.assertTrue(np.all(processed[:60, :] == 0))

    def test_image_region_crops_portrait_and_landscape_by_orientation(self) -> None:
        portrait = np.full((400, 200, 3), 20, dtype=np.uint8)
        cv2.rectangle(portrait, (0, 100), (199, 170), (120, 120, 120), 2)
        for x in range(10, 180, 12):
            cv2.rectangle(
                portrait,
                (x, 125),
                (x + 4, 131),
                (230, 230, 230),
                -1,
            )

        portrait_bounds = find_image_region(portrait)

        self.assertIsNotNone(portrait_bounds)
        assert portrait_bounds is not None
        self.assertLessEqual(portrait_bounds[3], 200)

        landscape = np.full((200, 400, 3), 20, dtype=np.uint8)
        cv2.rectangle(landscape, (220, 50), (399, 150), (120, 120, 120), 2)
        for x in range(230, 390, 12):
            cv2.rectangle(
                landscape,
                (x, 80),
                (x + 4, 86),
                (230, 230, 230),
                -1,
            )

        landscape_bounds = find_image_region(landscape)

        self.assertIsNotNone(landscape_bounds)
        assert landscape_bounds is not None
        self.assertGreaterEqual(landscape_bounds[0], 140)

    def test_finds_framed_text_panel_without_ocr(self) -> None:
        for scale in (1, 2, 4):
            with self.subTest(scale=scale):
                height, width = 120 * scale, 200 * scale
                top = height // 6
                bottom = top + height // 3 - max(2, height // 60)
                image = np.full((height, width, 3), 20, dtype=np.uint8)
                cv2.rectangle(
                    image,
                    (0, top),
                    (width - 1, bottom),
                    (120, 120, 120),
                    -1,
                )
                text_width = max(3, width // 50)
                text_height = max(5, height // 24)
                text_step = max(text_width + 1, width // 15)
                for y in (top + height // 12, top + height // 6):
                    for x in range(width // 20, width // 2, text_step):
                        cv2.rectangle(
                            image,
                            (x, y),
                            (x + text_width, y + text_height),
                            (20, 20, 20),
                            -1,
                        )

                bounds = find_dialogue_panel(image)

                self.assertIsNotNone(bounds)
                assert bounds is not None
                self.assertEqual(bounds[0], 0)
                self.assertEqual(bounds[2], width)
                self.assertLess(bounds[1], top)
                self.assertGreater(bounds[3], bottom)

    def test_prefers_text_dense_panel_over_taller_empty_panel(self) -> None:
        for scale in (1, 2, 4):
            with self.subTest(scale=scale):
                height, width = 260 * scale, 256 * scale
                first_top = height // 13
                panel_height = int(height * 0.3)
                second_top = int(height * 0.58)
                image = np.full((height, width, 3), 20, dtype=np.uint8)
                cv2.rectangle(
                    image,
                    (0, first_top),
                    (width - 1, first_top + panel_height),
                    (120, 120, 120),
                    -1,
                )
                cv2.rectangle(
                    image,
                    (0, second_top),
                    (width - 1, second_top + panel_height),
                    (120, 120, 120),
                    -1,
                )
                text_width = max(3, width // 60)
                text_height = max(5, height // 40)
                text_step = max(text_width + 1, width // 20)
                for x in range(width // 25, width // 3, text_step):
                    cv2.rectangle(
                        image,
                        (x, first_top + panel_height // 3),
                        (x + text_width, first_top + panel_height // 3 + text_height),
                        (20, 20, 20),
                        -1,
                    )
                for y in (
                    second_top + panel_height // 4,
                    second_top + panel_height // 2,
                ):
                    for x in range(width // 25, int(width * 0.9), text_step):
                        cv2.rectangle(
                            image,
                            (x, y),
                            (x + text_width, y + text_height),
                            (20, 20, 20),
                            -1,
                        )

                bounds = find_dialogue_panel(image)

                self.assertIsNotNone(bounds)
                assert bounds is not None
                self.assertGreater(bounds[1], height // 2)
                self.assertLess(bounds[3], height)

    def test_merges_alternate_punctuation_without_changing_word_hypotheses(self) -> None:
        primary = [
            [
                [[0, 0], [20, 0], [20, 32], [0, 32]],
                "Mother! You must have been excited'",
                0.96,
            ]
        ]
        alternate = [
            [
                [[0, 0], [15, 0], [15, 24], [0, 24]],
                "Mother: You must haye been excited",
                0.95,
            ]
        ]

        result = _merge_punctuation_hypotheses(primary, alternate, 4, 3)

        self.assertEqual(result[0][1], "Mother: You must have been excited")

    def test_low_confidence_uses_enhanced_result_when_it_scores_higher(self) -> None:
        box = [[0, 0], [20, 0], [20, 10], [0, 10]]
        ocr = FakeOCR(
            [
                [[box, "unreadable", 0.6]],
                [[box, "recognized", 0.95]],
            ]
        )
        image = np.zeros((40, 60, 3), dtype=np.uint8)
        baseline = np.zeros((20, 20, 3), dtype=np.uint8)
        enhanced = np.ones((20, 20, 3), dtype=np.uint8)

        with patch(
            "rapid_ocr.cli._prepare_image",
            side_effect=[
                (baseline, 0, 0, 1),
                (enhanced, 0, 0, 1),
            ],
        ) as prepare_image:
            detections, processed = recognize_image(image, ocr)

        self.assertEqual(ocr.call_count, 2)
        self.assertEqual(prepare_image.call_count, 2)
        self.assertEqual(detections[0]["text"], "recognized")
        self.assertIs(processed, enhanced)

    def test_high_confidence_keeps_original_preprocessing(self) -> None:
        box = [[0, 0], [20, 0], [20, 10], [0, 10]]
        ocr = FakeOCR([[[box, "Mother: Hello!", 0.96]]])
        image = np.zeros((40, 60, 3), dtype=np.uint8)
        processed_image = np.zeros((20, 20, 3), dtype=np.uint8)

        with patch(
            "rapid_ocr.cli._prepare_image",
            return_value=(processed_image, 0, 0, 1),
        ) as prepare_image:
            detections, processed = recognize_image(image, ocr)

        self.assertEqual(ocr.call_count, 1)
        self.assertEqual(prepare_image.call_count, 1)
        self.assertEqual(detections[0]["text"], "Mother: Hello!")
        self.assertIs(processed, processed_image)


if __name__ == "__main__":
    unittest.main()
