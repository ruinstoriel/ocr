import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from niquests.exceptions import RequestException

from rapid_ocr.nextcloud_talk import (
    NextcloudTalkConfig,
    NextcloudTalkConfigurationError,
    NextcloudTalkError,
    format_analysis_message,
    send_talk_message,
)


class NextcloudTalkTests(unittest.IsolatedAsyncioTestCase):
    def test_missing_configuration_names_required_variables(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(NextcloudTalkConfigurationError) as context:
                NextcloudTalkConfig.from_env()

        self.assertIn("NEXTCLOUD_URL", str(context.exception))
        self.assertIn("NEXTCLOUD_TALK_TOKEN", str(context.exception))

    async def test_sends_to_configured_conversation_and_closes_session(self) -> None:
        adapter = SimpleNamespace(close=AsyncMock())
        talk = SimpleNamespace(
            send_message=AsyncMock(return_value=SimpleNamespace(message_id=42))
        )
        client = SimpleNamespace(
            _session=SimpleNamespace(adapter=adapter),
            talk=talk,
        )
        config = NextcloudTalkConfig(
            "https://nextcloud.example.com", "user", "password", "conversation"
        )

        with patch("rapid_ocr.nextcloud_talk.AsyncNextcloud", return_value=client):
            message_id = await send_talk_message("analysis", config)

        self.assertEqual(message_id, 42)
        talk.send_message.assert_awaited_once_with(
            "analysis", conversation="conversation"
        )
        adapter.close.assert_awaited_once()

    async def test_send_errors_are_reported_and_session_is_closed(self) -> None:
        adapter = SimpleNamespace(close=AsyncMock())
        talk = SimpleNamespace(
            send_message=AsyncMock(side_effect=RequestException("network error"))
        )
        client = SimpleNamespace(
            _session=SimpleNamespace(adapter=adapter),
            talk=talk,
        )
        config = NextcloudTalkConfig(
            "https://nextcloud.example.com", "user", "password", "conversation"
        )

        with patch("rapid_ocr.nextcloud_talk.AsyncNextcloud", return_value=client):
            with self.assertRaises(NextcloudTalkError):
                await send_talk_message("analysis", config)

        adapter.close.assert_awaited_once()

    def test_formats_recognition_and_language_analysis(self) -> None:
        message = format_analysis_message(
            [{"text": "Good morning"}],
            {
                "translation": "早上好",
                "sentences": [
                    {
                        "original": "Good morning",
                        "translation": "早上好",
                        "words": [
                            {
                                "word": "Good",
                                "meaning": "好",
                                "part_of_speech": "形容词",
                            },
                            {
                                "word": "Good",
                                "meaning": "好",
                                "part_of_speech": "形容词",
                            },
                            {
                                "word": "morning",
                                "meaning": "早晨",
                                "part_of_speech": "名词",
                            },
                        ],
                        "phrases": [],
                        "grammar": [],
                    }
                ],
            },
        )

        self.assertIn("Good morning", message)
        self.assertIn("完整译文：\n早上好", message)
        self.assertIn("译文：早上好", message)
        self.assertIn(
            "单词：Good（好，形容词）；morning（早晨，名词）",
            message,
        )
        self.assertNotIn("\nGood（", message)

    def test_formats_cross_line_recognition_as_combined_text(self) -> None:
        message = format_analysis_message(
            [
                {"text": "Lower"},
                {"text": "your"},
                {"text": "guard,"},
                {"text": "and"},
                {"text": "you"},
                {"text": "allow"},
                {"text": "the enemy"},
                {"text": "in!"},
            ],
            {
                "translation": "放下你的防备，让敌人进来！",
                "sentences": [
                    {
                        "original": "Lower your guard, and you allow the enemy in!",
                        "translation": "放下你的防备，让敌人进来！",
                        "words": [],
                        "phrases": [],
                        "grammar": [],
                    }
                ],
            },
        )

        self.assertIn(
            "识别文本：\nLower your guard, and you allow the enemy in!",
            message,
        )
        self.assertNotIn("- Lower", message)


if __name__ == "__main__":
    unittest.main()
