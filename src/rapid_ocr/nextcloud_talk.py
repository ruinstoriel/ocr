import os
from dataclasses import dataclass

from nc_py_api import AsyncNextcloud, NextcloudException
from niquests.exceptions import RequestException


class NextcloudTalkConfigurationError(RuntimeError):
    pass


class NextcloudTalkError(RuntimeError):
    pass


@dataclass(frozen=True)
class NextcloudTalkConfig:
    url: str
    username: str
    password: str
    conversation: str

    @classmethod
    def from_env(cls) -> "NextcloudTalkConfig":
        names = {
            "url": "NEXTCLOUD_URL",
            "username": "NC_AUTH_USER",
            "password": "NC_AUTH_PASS",
            "conversation": "NEXTCLOUD_TALK_TOKEN",
        }
        values = {key: os.getenv(name, "") for key, name in names.items()}
        missing = [name for key, name in names.items() if not values[key].strip()]
        if missing:
            raise NextcloudTalkConfigurationError(
                f"Missing Nextcloud configuration: {', '.join(missing)}"
            )
        return cls(
            url=values["url"].strip(),
            username=values["username"].strip(),
            password=values["password"],
            conversation=values["conversation"].strip(),
        )


async def send_talk_message(
    message: str, config: NextcloudTalkConfig
) -> int | str:
    client = AsyncNextcloud(
        nextcloud_url=config.url,
        nc_auth_user=config.username,
        nc_auth_pass=config.password,
    )
    try:
        result = await client.talk.send_message(
            message, conversation=config.conversation
        )
    except (NextcloudException, RequestException, TimeoutError) as error:
        raise NextcloudTalkError(
            "Could not send the message to Nextcloud Talk"
        ) from error
    finally:
        for name in ("adapter", "adapter_dav"):
            adapter = getattr(client._session, name, None)
            if adapter is not None:
                await adapter.close()
    return result.message_id


def format_analysis_message(
    detections: list[dict[str, object]], analysis: dict[str, object]
) -> str:
    lines = ["OCR 识别与分析结果", "识别文本："]
    sentences = analysis.get("sentences", [])
    recognized_text = ""
    if isinstance(sentences, list):
        recognized_text = " ".join(
            str(sentence.get("original", "")).strip()
            for sentence in sentences
            if isinstance(sentence, dict)
            and str(sentence.get("original", "")).strip()
        )
    if not recognized_text:
        recognized_text = " ".join(
            text
            for detection in detections
            if (text := str(detection.get("text", "")).strip())
        )
    if recognized_text:
        lines.append(recognized_text)
    else:
        lines.append("未检测到文本")

    lines.extend(["", "完整译文：", str(analysis.get("translation", ""))])
    for index, sentence in enumerate(analysis.get("sentences", []), start=1):
        if not isinstance(sentence, dict):
            continue
        lines.extend(
            [
                "",
                f"{index}. {sentence.get('original', '')}",
                f"译文：{sentence.get('translation', '')}",
            ]
        )
        words = sentence.get("words", [])
        if isinstance(words, list):
            formatted_words: list[str] = []
            seen_words: set[str] = set()
            for word in words:
                if not isinstance(word, dict):
                    continue
                text = str(word.get("word", "")).strip()
                if not text:
                    continue
                normalized = text.casefold()
                if normalized in seen_words:
                    continue
                seen_words.add(normalized)
                meaning = str(word.get("meaning", "")).strip()
                part_of_speech = str(word.get("part_of_speech", "")).strip()
                details = "，".join(
                    detail for detail in (meaning, part_of_speech) if detail
                )
                formatted_words.append(
                    f"{text}（{details}）" if details else text
                )
            if formatted_words:
                lines.append("单词：" + "；".join(formatted_words))
        phrases = sentence.get("phrases", [])
        if phrases:
            lines.append(
                "短语：" + "；".join(
                    f"{phrase.get('phrase', '')}：{phrase.get('meaning', '')}"
                    for phrase in phrases
                )
            )
        grammar = sentence.get("grammar", [])
        if grammar:
            lines.append(
                "句式：" + "；".join(
                    f"{item.get('pattern', '')}：{item.get('explanation', '')}"
                    for item in grammar
                )
            )
    return "\n".join(lines)
