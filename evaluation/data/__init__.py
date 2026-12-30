"""Original prompt text and one-turn Qwen3 chat formatting."""
import json
from pathlib import Path

# Wording, punctuation and line breaks are part of the measured input.
PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_bytes())


def render(prompt: str) -> str:
    """Match Qwen3's single user turn with enable_thinking=False, without a BOS."""
    return ("<|im_start|>user\n" + prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
