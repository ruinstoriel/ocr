import unittest
from unittest.mock import patch

import cv2
import numpy as np
from rapidocr.utils.output import RapidOCROutput

from rapid_ocr.cli import (
    _find_dialogue_panel,
    _merge_punctuation_hypotheses,
    recognize_image,
)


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
    def test_finds_framed_text_panel_without_ocr(self) -> None:
        image = np.full((120, 200, 3), 20, dtype=np.uint8)
        cv2.rectangle(image, (0, 20), (199, 80), (120, 120, 120), 2)
        for y in (35, 55):
            for x in range(10, 110, 12):
                cv2.rectangle(image, (x, y), (x + 4, y + 6), (230, 230, 230), -1)

        bounds = _find_dialogue_panel(image)

        self.assertIsNotNone(bounds)
        assert bounds is not None
        self.assertEqual(bounds[0], 0)
        self.assertEqual(bounds[2], image.shape[1])
        self.assertLess(bounds[1], 20)
        self.assertGreater(bounds[3], 80)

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
