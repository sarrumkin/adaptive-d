"""Serve independent prompts with one target, a stock DSpark and two optional heads."""
import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

HEADS = {"stock": 0, "gazeta": 1, "python": 2}
CODE_OUTPUT = re.compile(
    r"\b(?:write|implement|define|provide|return|complete|create|generate|give me)\b[^.!?\n]{0,80}\b(?:function|implementation|code|script)\b"
    r"|(?:напиш\w*|реализ\w*|верни|создай|допиши)[^.!?\n]{0,80}(?:функци\w*|скрипт\w*|код\b)"
    r"|\bdef\s+\w+\s*\(")
PROSE_ONLY = re.compile(r"\b(?:no code|without (?:writing )?code|in words only)\b|без кода|словами без")
RU_OUTPUT = re.compile(r"\b(?:in russian|into russian)\b|по[ -]русски|на русском|на русский\b")
EN_OUTPUT = re.compile(r"\b(?:in english|into english)\b|по[ -]английски|на английском|на английский\b")
NON_RU_OUTPUT = re.compile(r"\b(?:in|into) (?:french|german|spanish|chinese|japanese|italian)\b|на (?:французск|немецк|испанск|китайск|японск|итальянск)")


def choose_head(prompt):
    """Use only the current request text, before tokenization and generation."""
    text = prompt.casefold()
    code_language = re.search(r"\b(?:python[23]?|питон\w*|пайтон\w*)\b|\bdef\s+\w+\s*\(", text)
    if code_language and CODE_OUTPUT.search(text) and not PROSE_ONLY.search(text):
        return "python"
    ru, en = bool(RU_OUTPUT.search(text)), bool(EN_OUTPUT.search(text))
    if NON_RU_OUTPUT.search(text) or en:
        return "stock"
    if ru:
        return "gazeta"
    letters = sum(ch.isalpha() for ch in text)
    russian = len(re.findall("[а-яё]", text))
    return "gazeta" if russian >= 3 and russian >= .65 * letters else "stock"


def chat_prompt(text):
    if not text.strip() or any(mark in text for mark in ("<|im_start|>", "<|im_end|>", "<|startoftext|>")):
        raise ValueError("Expected a nonempty plain user message")
    return "<|startoftext|><|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"


def complete(api, generate, prompt, cap, fixed=None):
    """Tokenize the user message and send the selected head with the same request."""
    head = fixed if fixed is not None else choose_head(prompt)
    ids = api("tokenize", {"content": chat_prompt(prompt), "add_special": False, "parse_special": True})["tokens"]
    def dispatch(endpoint, body):
        return api(endpoint, dict(body, draft_vocab=HEADS[head]))
    result = generate(dispatch, ids, cap)
    result["head"] = head
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*", help="Each argument is a separate user request. With no arguments read one request per line.")
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--json", action="store_true", help="Include head, output, token IDs and server timings.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 2048:
        parser.error("--max-tokens must be between 1 and 2048")
    root = args.root.resolve()
    sys.path.insert(0, str(root / "experiments/drafter-pruning/scripts"))
    from transport import generate, server
    assets = root / "experiments/drafter-pruning/local-assets/models"
    directory = root / "tmp/adaptive-free-heads"
    for name in ("1.bin", "2.bin"):
        if not (directory / name).is_file():
            parser.error("Missing packed head. Run prepare_heads.py first.")
    with tempfile.TemporaryDirectory() as work:
        with server(root / "tmp/adaptive-free-build/bin/llama-server", assets / "LFM2.5-2.6B-Q8_0.gguf",
                    assets / "LFM2.5-2.6B-DSpark-Q8_0.gguf", Path(work) / "server.log", depth=2,
                    extra_args=("--load-mode", "none"), extra_env={"DSPARK_ADAPTIVE_DIR": str(directory), "LLAMA_DSPARK_NATIVE_D2T": "0"}) as api:
            prompts = args.prompts or (line.rstrip("\n") for line in sys.stdin if line.strip())
            for prompt in prompts:
                result = complete(api, generate, prompt, args.max_tokens)
                if args.json:
                    print(json.dumps(result, ensure_ascii=False), flush=True)
                else:
                    print(f"[{result['head']}] {result['text']}", flush=True)

if __name__ == "__main__":
    main()
