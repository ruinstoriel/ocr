import json
import unittest
from unittest.mock import patch

from rapid_ocr.llamacpp import LlamaCppClient, _speaker_parts


class LlamaCppSpeakerPrefixTests(unittest.TestCase):
    def test_first_word_is_speaker_even_when_followed_by_exclamation_mark(self) -> None:
        self.assertEqual(
            _speaker_parts("Mother! It's about time!"),
            ("Mother!", "It's about time!"),
        )
        self.assertEqual(
            _speaker_parts("mother: I am tired."),
            ("mother:", "I am tired."),
        )
        self.assertIsNone(_speaker_parts("Mother!"))

    def test_analyzes_combined_dialogue_in_one_request(self) -> None:
        original_lines = ["Mother! It's about time!", "Alice: I found it."]
        body_lines = ["It's about time!", "I found it."]
        analysis = {
            "translation": "总算到了！我找到它了。",
            "sentences": [
                {
                    "original": body_lines[0],
                    "translation": "总算到了！",
                    "words": [],
                    "phrases": [],
                    "grammar": [],
                },
                {
                    "original": body_lines[1],
                    "translation": "我找到它了。",
                    "words": [],
                    "phrases": [],
                    "grammar": [],
                },
            ],
        }

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self) -> bytes:
                body = {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(analysis, ensure_ascii=False)
                            }
                        }
                    ]
                }
                return json.dumps(body, ensure_ascii=False).encode("utf-8")

        client = LlamaCppClient()
        with patch(
            "rapid_ocr.llamacpp.urlopen", return_value=FakeResponse()
        ) as urlopen:
            result = client.analyze(original_lines, "简体中文")

        request = urlopen.call_args.args[0]
        request_body = json.loads(request.data.decode("utf-8"))
        system_prompt = request_body["messages"][0]["content"]
        user_prompt = request_body["messages"][1]["content"]
        self.assertEqual(urlopen.call_count, 1)
        self.assertIn("结合上下文统一理解和翻译", system_prompt)
        self.assertIn("说话人标签（仅作上下文，不翻译）", user_prompt)
        self.assertIn("1. It's about time!\n2. I found it.", user_prompt)
        self.assertEqual(
            [sentence["original"] for sentence in result["sentences"]],
            original_lines,
        )
        self.assertEqual(result["translation"], "总算到了！我找到它了。")
        self.assertNotIn("妈妈", result["translation"])


if __name__ == "__main__":
    unittest.main()
