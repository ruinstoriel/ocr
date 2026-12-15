import json
import unittest
from unittest.mock import patch

from rapid_ocr.llamacpp import LlamaCppClient


class LlamaCppAnalysisTests(unittest.TestCase):
    def test_analyzes_combined_dialogue_in_one_request(self) -> None:
        original_lines = ["Mother! It's about time!", "Alice: I found it."]
        analysis = {
            "translation": "总算到了！我找到它了。",
            "sentences": [
                {
                    "original": original_lines[0],
                    "translation": "总算到了！",
                    "words": [],
                    "phrases": [],
                    "grammar": [],
                },
                {
                    "original": original_lines[1],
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

        with patch.dict(
            "os.environ", {"LLAMACPP_BASE_URL": "http://localhost/v1"}
        ):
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
        self.assertNotIn("说话人标签", system_prompt + user_prompt)
        self.assertIn(
            "1. Mother! It's about time!\n2. Alice: I found it.", user_prompt
        )
        self.assertEqual(
            [sentence["original"] for sentence in result["sentences"]],
            original_lines,
        )
        self.assertEqual(result["translation"], "总算到了！我找到它了。")

    def test_integrates_cross_line_fragments_before_sentence_analysis(self) -> None:
        original_lines = [
            "Well, you'd better not let that giddiness get you into",
            "any",
            "trouble. I want you to behave yourself",
            "today!",
        ]
        analysis = {
            "target_language": "简体中文",
            "translation": "好吧，你最好别让那股轻浮劲儿给你惹上麻烦。我要你今天规矩点！",
            "sentences": [
                {
                    "original": "Well, you'd better not let that giddiness get you into any trouble.",
                    "translation": "好吧，你最好别让那股轻浮劲儿给你惹上麻烦。",
                    "words": [],
                    "phrases": [],
                    "grammar": [],
                },
                {
                    "original": "I want you to behave yourself today!",
                    "translation": "我要你今天规矩点！",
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

        with patch.dict(
            "os.environ", {"LLAMACPP_BASE_URL": "http://localhost/v1"}
        ):
            client = LlamaCppClient()
        with patch(
            "rapid_ocr.llamacpp.urlopen", return_value=FakeResponse()
        ) as urlopen:
            result = client.analyze(original_lines, "简体中文")

        request_body = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        system_prompt = request_body["messages"][0]["content"]
        self.assertIn("第一步先将跨行", system_prompt)
        self.assertIn("不得先逐行翻译", system_prompt)
        self.assertEqual(
            [sentence["original"] for sentence in result["sentences"]],
            [
                "Well, you'd better not let that giddiness get you into any trouble.",
                "I want you to behave yourself today!",
            ],
        )
        self.assertLess(len(result["sentences"]), len(original_lines))


if __name__ == "__main__":
    unittest.main()
