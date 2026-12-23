import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from rapid_ocr.cli import _prepare_region, main, recognize_image
from rapid_ocr.line_cropping import crop_text_lines, normalize_band, stroke_width
from rapid_ocr.onnx_recognizer import ONNXRecognizer, _decode_ctc, _prepare_line


class FakeRecognizer:
    def __init__(self) -> None:
        self.images: list[np.ndarray] = []

    def prepare_lines(self, images: list[np.ndarray]) -> list[np.ndarray]:
        self.images = images
        return [_prepare_line(image) for image in images]

    def recognize_prepared(
        self, images: list[np.ndarray]
    ) -> list[tuple[str, float]]:
        return [(f"line {index}", 0.9) for index in range(1, len(images) + 1)]


class LineCroppingTests(unittest.TestCase):
    def test_keeps_a_sample_scale_and_normalizes_large_strokes(self) -> None:
        reference = np.zeros((32, 128), dtype=np.uint8)
        reference[2:30, 20:24] = 255
        self.assertEqual(stroke_width(reference), 4)
        self.assertIs(normalize_band(reference), reference)

        large = np.zeros((120, 120), dtype=np.uint8)
        large[:, 20:44] = 255
        normalized = normalize_band(large)

        self.assertEqual(normalized.shape, (20, 20))
        self.assertEqual(stroke_width(normalized), 4)
        self.assertEqual(set(np.unique(normalized)), {0, 255})

    def test_crops_dark_text_lines_and_preserves_original_coordinates(self) -> None:
        image = np.full((100, 120, 3), 255, dtype=np.uint8)
        cv2.putText(
            image, "First", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
        )
        cv2.putText(
            image, "Second", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
        )

        lines = crop_text_lines(image)

        self.assertEqual(len(lines), 2)
        self.assertLess(lines[0][1][3], lines[1][1][1])
        self.assertTrue(all(line.shape[1] == image.shape[1] for line, _ in lines))

    def test_crops_light_text_on_dark_background(self) -> None:
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        cv2.putText(
            image, "Text", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )

        lines = crop_text_lines(image)

        self.assertEqual(len(lines), 1)
        self.assertLess(lines[0][1][1], 45)
        self.assertGreater(lines[0][1][3], 45)

    def test_blank_image_has_no_lines(self) -> None:
        image = np.full((50, 80, 3), 255, dtype=np.uint8)

        self.assertEqual(crop_text_lines(image), [])

    def test_rejects_unsupported_image_shape(self) -> None:
        with self.assertRaises(ValueError):
            crop_text_lines(np.zeros((20, 20, 4), dtype=np.uint8))


class RecognitionPipelineTests(unittest.TestCase):
    def test_shrinks_original_bounds_then_upscales_four_times(self) -> None:
        image = np.full((100, 120, 3), 32, dtype=np.uint8)

        with patch(
            "rapid_ocr.cli.find_image_region",
            return_value=(10, 10, 90, 90),
        ):
            region, offset_x, offset_y, scale = _prepare_region(image)

        self.assertEqual((offset_x, offset_y, scale), (10, 14, 4))
        self.assertEqual(region.shape[:2], (288, 320))

    def test_saves_full_bounds_and_recognizes_each_line(self) -> None:
        image = np.full((100, 120, 3), 255, dtype=np.uint8)
        cv2.putText(
            image, "First", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
        )
        cv2.putText(
            image, "Second", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
        )
        recognizer = FakeRecognizer()

        with patch(
            "rapid_ocr.cli.find_image_region",
            return_value=(0, 0, image.shape[1], image.shape[0]),
        ):
            detections, processed, crops = recognize_image(image, recognizer)

        self.assertEqual([item["text"] for item in detections], ["line 1", "line 2"])
        self.assertEqual(len(recognizer.images), 2)
        self.assertEqual(detections[0]["box"][0][0], 0)
        self.assertGreater(detections[1]["box"][0][1], detections[0]["box"][0][1])
        self.assertEqual(processed.shape[:2], (360, 480))
        self.assertTrue(
            all(line.shape[0] < processed.shape[0] for line in recognizer.images)
        )
        self.assertEqual(len(crops), 2)
        self.assertTrue(all(set(np.unique(crop)) <= {0, 255} for crop in crops))
        self.assertEqual(set(np.unique(processed)), {0, 255})

    def test_preprocessed_binary_image_skips_region_cropping(self) -> None:
        image = np.zeros((90, 300, 3), dtype=np.uint8)
        cv2.putText(
            image, "First", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
        cv2.putText(
            image, "Second", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
        image[np.any(image > 0, axis=2)] = 255
        recognizer = FakeRecognizer()

        with patch(
            "rapid_ocr.cli.find_image_region", return_value=None
        ) as find_region:
            detections, processed, crops = recognize_image(image, recognizer)

        find_region.assert_not_called()
        self.assertEqual([item["text"] for item in detections], ["line 1", "line 2"])
        self.assertEqual(processed.shape, image.shape[:2])
        self.assertEqual(len(crops), 2)

    def test_cli_saves_indexed_line_crops(self) -> None:
        image = np.full((100, 120, 3), 255, dtype=np.uint8)
        cv2.putText(
            image, "First", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
        )
        cv2.putText(
            image, "Second", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1
        )

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.png"
            crop_dir = Path(directory) / "crops"
            self.assertTrue(cv2.imwrite(str(input_path), image))
            with (
                patch("rapid_ocr.cli.create_ocr", return_value=FakeRecognizer()),
                patch(
                    "rapid_ocr.cli.find_image_region",
                    return_value=(0, 0, image.shape[1], image.shape[0]),
                ),
            ):
                self.assertEqual(
                    main([str(input_path), "--save-crops", str(crop_dir)]), 0
                )

            first = cv2.imread(str(crop_dir / "line_1.png"))
            second = cv2.imread(str(crop_dir / "line_2.png"))
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertLess(first.shape[0], 360)
            self.assertLess(second.shape[0], 360)
            self.assertEqual(first.shape[1], 480)
            self.assertEqual(second.shape[1], 480)

    def test_missing_model_is_reported_without_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recognizer = ONNXRecognizer(Path(directory) / "missing.onnx")

            with self.assertRaisesRegex(FileNotFoundError, "ONNX recognition model"):
                recognizer.recognize_line(np.zeros((10, 10, 3), dtype=np.uint8))


class ONNXPreprocessingTests(unittest.TestCase):
    def test_prepares_white_text_on_black_model_input(self) -> None:
        line = np.full((12, 80, 3), 255, dtype=np.uint8)
        cv2.putText(
            line, "OCR", (25, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1
        )

        prepared = _prepare_line(line)

        self.assertEqual(prepared.shape[0], 48)
        self.assertEqual(prepared.shape[1] % 4, 0)
        self.assertEqual(prepared.dtype, np.float32)
        self.assertEqual(set(np.unique(prepared)), {0.0, 1.0})

    def test_does_not_rescale_already_binarized_model_input(self) -> None:
        line = np.zeros((32, 300), dtype=np.uint8)
        cv2.putText(
            line, "OCR", (40, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2
        )

        prepared = _prepare_line(line)

        self.assertEqual(prepared.shape[0], 48)
        self.assertLess(prepared.shape[1], 300)
        self.assertEqual(float(prepared.min()), 0.0)
        self.assertEqual(float(prepared.max()), 1.0)

    def test_ctc_decoder_collapses_repeats_but_keeps_repeats_after_blank(self) -> None:
        class_indices = [0, 1, 1, 0, 1, 2, 0]
        logits = np.full((len(class_indices), 3), -5.0, dtype=np.float32)
        logits[np.arange(len(class_indices)), class_indices] = 5.0

        text, confidence = _decode_ctc(logits, ["a", "b"], blank_index=0)

        self.assertEqual(text, "aab")
        self.assertGreater(confidence, 0.99)


if __name__ == "__main__":
    unittest.main()
