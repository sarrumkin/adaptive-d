"""One-turn Qwen3 chat format shared by evaluation and interactive inference."""


def render(prompt: str) -> str:
    """Match Qwen3's single user turn with enable_thinking=False, without a BOS."""
    return ("<|im_start|>user\n" + prompt + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
