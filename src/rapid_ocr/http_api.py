from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from .cli import create_ocr, recognize_image
from .llamacpp import LlamaCppClient, LlamaCppError
from .nextcloud_talk import (
    NextcloudTalkConfig,
    NextcloudTalkConfigurationError,
    NextcloudTalkError,
    format_analysis_message,
    send_talk_message,
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def create_app() -> FastAPI:
    app = FastAPI(title="ONNX OCR API", version="0.1.0")
    ocr = create_ocr()
    llama = LlamaCppClient()
    ocr_lock = Lock()

    def read_image(file: UploadFile) -> np.ndarray:
        image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(image_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds 20 MiB limit")

        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None:
            raise HTTPException(
                status_code=400, detail="Uploaded file is not a valid image"
            )
        return image

    def run_ocr(image: np.ndarray) -> list[dict[str, object]]:
        with ocr_lock:
            try:
                detections, _, _ = recognize_image(image, ocr)
            except (FileNotFoundError, RuntimeError) as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
        return detections

    def analyze_image(
        image: np.ndarray, target_language: str
    ) -> dict[str, object]:
        detections = run_ocr(image)
        if not detections:
            return {
                "detections": [],
                "analysis": {
                    "target_language": target_language,
                    "translation": "",
                    "sentences": [],
                },
            }

        try:
            analysis = llama.analyze(
                [str(detection["text"]) for detection in detections],
                target_language,
            )
        except LlamaCppError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return {"detections": detections, "analysis": analysis}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ocr")
    def recognize(file: UploadFile = File(...)) -> list[dict[str, object]]:
        return run_ocr(read_image(file))

    @app.post("/ocr/analyze")
    def recognize_and_analyze(
        file: UploadFile = File(...),
        target_language: str = Form("简体中文", min_length=1, max_length=40),
    ) -> dict[str, object]:
        target_language = target_language.strip()
        if not target_language:
            raise HTTPException(
                status_code=422, detail="target_language must not be blank"
            )
        return analyze_image(read_image(file), target_language)

    @app.post("/ocr/analyze/send")
    async def recognize_analyze_and_send(
        file: UploadFile = File(...),
        target_language: str = Form("简体中文", min_length=1, max_length=40),
    ) -> dict[str, object]:
        target_language = target_language.strip()
        if not target_language:
            raise HTTPException(
                status_code=422, detail="target_language must not be blank"
            )
        try:
            config = NextcloudTalkConfig.from_env()
        except NextcloudTalkConfigurationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        image = await run_in_threadpool(read_image, file)
        result = await run_in_threadpool(analyze_image, image, target_language)
        message = format_analysis_message(
            result["detections"], result["analysis"]
        )
        try:
            message_id = await send_talk_message(message, config)
        except NextcloudTalkError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        result["talk"] = {"sent": True, "message_id": message_id}
        return result

    return app


app = create_app()
