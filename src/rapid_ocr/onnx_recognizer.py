"""ONNX Runtime interface for the exported text recognizer."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def _prepare_line(
    image: np.ndarray,
    *,
    height: int = 48,
    content_padding: int = 18,
    binarize_threshold: int = 220,
) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("line image must be grayscale or BGR")

    if gray.size == 0:
        raise ValueError("line image must not be empty")

    is_binary = bool(np.all((gray == 0) | (gray == 255)))
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if np.median(border) >= 127:
        gray = cv2.bitwise_not(gray)

    if not is_binary:
        gray = cv2.threshold(
            gray, binarize_threshold, 255, cv2.THRESH_BINARY
        )[1]
    content_mask = gray
    content_y, content_x = np.nonzero(content_mask)
    if content_x.size == 0:
        raise ValueError("line image has no visible content")

    left = max(0, int(content_x.min()) - content_padding)
    right = min(gray.shape[1], int(content_x.max()) + content_padding + 1)
    top = max(0, int(content_y.min()) - content_padding)
    bottom = min(gray.shape[0], int(content_y.max()) + content_padding + 1)
    content = gray[top:bottom, left:right]

    if content.shape[0] > height:
        width = max(1, round(content.shape[1] * height / content.shape[0]))
        content = cv2.resize(
            content, (width, height), interpolation=cv2.INTER_NEAREST
        )

    canvas = np.zeros((height, content.shape[1]), dtype=np.uint8)
    top = (height - content.shape[0]) // 2
    canvas[top : top + content.shape[0], :] = content
    width = ((canvas.shape[1] + 3) // 4) * 4
    if width != canvas.shape[1]:
        canvas = cv2.copyMakeBorder(
            canvas, 0, 0, 0, width - canvas.shape[1], cv2.BORDER_CONSTANT, value=0
        )
    return canvas.astype(np.float32) / 255.0


def _decode_ctc(
    logits: np.ndarray, characters: list[str], blank_index: int
) -> tuple[str, float]:
    if logits.ndim != 2 or logits.shape[1] != len(characters) + 1:
        raise RuntimeError(
            "Unexpected CTC output shape "
            f"{logits.shape}; expected (time, {len(characters) + 1})"
        )
    if not np.isfinite(logits).all():
        raise RuntimeError("ONNX recognizer returned non-finite logits")

    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    indices = np.argmax(logits, axis=1)

    result: list[str] = []
    confidences: list[float] = []
    previous = blank_index
    for time_index, class_index_value in enumerate(indices):
        class_index = int(class_index_value)
        if class_index != blank_index and class_index != previous:
            character_index = class_index - 1
            if character_index < 0 or character_index >= len(characters):
                raise RuntimeError(
                    f"CTC class index {class_index} is outside the character table"
                )
            result.append(characters[character_index])
            confidences.append(float(probabilities[time_index, class_index]))
        previous = class_index

    confidence = float(np.mean(confidences)) if confidences else 0.0
    return "".join(result), confidence


class ONNXRecognizer:
    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or (
            Path(__file__).resolve().parents[2] / "pt" / "ct_rec.onnx"
        )
        self._session: ort.InferenceSession | None = None
        self._characters: list[str] | None = None
        self._blank_index: int | None = None
        self._image_height: int | None = None

    def _get_session(self) -> ort.InferenceSession:
        if self._session is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"ONNX recognition model not found: {self.model_path}"
                )
            session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            metadata = session.get_modelmeta().custom_metadata_map
            try:
                self._characters = metadata["character"].splitlines()
                self._blank_index = int(metadata["blank_index"])
                height = int(metadata["img_height"])
            except (KeyError, ValueError) as error:
                raise RuntimeError(
                    "ONNX model is missing valid character, blank_index, or "
                    "img_height metadata"
                ) from error
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if (
                len(inputs) != 1
                or len(outputs) != 1
                or inputs[0].shape[1:3] != [1, height]
                or len(outputs[0].shape) != 3
                or outputs[0].shape[-1] != len(self._characters) + 1
                or self._blank_index != 0
            ):
                raise RuntimeError(
                    "ONNX model input/output signature does not match the "
                    "supported single-channel CTC recognizer"
                )
            self._session = session
            self._image_height = height
        return self._session

    def prepare_lines(self, images: list[np.ndarray]) -> list[np.ndarray]:
        if not images:
            return []
        self._get_session()
        if self._image_height is None:
            raise RuntimeError("ONNX model image height was not initialized")
        return [
            _prepare_line(image, height=self._image_height) for image in images
        ]

    def recognize_prepared(
        self, prepared: list[np.ndarray]
    ) -> list[tuple[str, float]]:
        if not prepared:
            return []
        session = self._get_session()
        if self._image_height is None:
            raise RuntimeError("ONNX model image height was not initialized")
        if any(
            image.ndim != 2
            or image.shape[0] != self._image_height
            or image.shape[1] % 4 != 0
            for image in prepared
        ):
            raise ValueError("prepared images must be 48-high with width divisible by 4")
        batch_width = max(image.shape[1] for image in prepared)
        batch = np.zeros(
            (len(prepared), 1, prepared[0].shape[0], batch_width),
            dtype=np.float32,
        )
        for index, image in enumerate(prepared):
            batch[index, 0, :, : image.shape[1]] = image

        output = session.run(
            [session.get_outputs()[0].name],
            {session.get_inputs()[0].name: batch},
        )[0]
        if output.shape[0] != len(prepared):
            raise RuntimeError(
                f"ONNX model returned {output.shape[0]} results for "
                f"{len(prepared)} input lines"
            )
        if self._characters is None or self._blank_index is None:
            raise RuntimeError("ONNX character metadata was not initialized")
        return [
            _decode_ctc(logits, self._characters, self._blank_index)
            for logits in output
        ]

    def recognize_lines(
        self, images: list[np.ndarray]
    ) -> list[tuple[str, float]]:
        return self.recognize_prepared(self.prepare_lines(images))

    def recognize_line(self, image: np.ndarray) -> tuple[str, float]:
        return self.recognize_lines([image])[0]
