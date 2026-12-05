"""One quality check per isolated container, with the authors' pinned test functions."""
import json
import re
import sys


def code_answer(item):
    from bigcodebench.eval import untrusted_check
    from bigcodebench.sanitize import sanitize

    candidate = item["candidate"] if item["gold"] else sanitize(item["candidate"], item["entry_point"])
    status, details = untrusted_check(candidate, item["test"], item["entry_point"], 30*1024, 30*1024, 10)
    return dict(correct=status=="pass",status=status,details=details,extracted=candidate)


def math_answer(item):
    from langdetect import DetectorFactory, detect_langs, LangDetectException
    # The pinned release omits the package initializer that re-exports its own class.
    import bundled.symeval as symeval
    from bundled.symeval.core import EvaluatorMath
    symeval.EvaluatorMath = EvaluatorMath
    from run_eval import extract_boxed_content, math_equal

    text = item["candidate"]
    boxes = extract_boxed_content(text)
    answer = boxes[0] if boxes else None
    language_text = re.sub(r'\$\$.*?\$\$|\\\(.*?\\\)|\\\[.*?\\\]', '', text, flags=re.DOTALL)
    language_text = re.sub(r'\$[^$]*\$', '', language_text)
    DetectorFactory.seed = 42
    short = len(language_text) <= 15
    languages = []
    if not short:
        try:
            languages = [r.lang for r in detect_langs(language_text)]
        except LangDetectException:
            pass
    return dict(correct=bool(math_equal(answer,item["reference"])),extracted=answer,boxes=len(boxes),
                language_correct=short or languages==[item["family"]],language_short=short,languages=languages)


if __name__ == "__main__":
    item = json.load(sys.stdin)
    output = code_answer(item) if item["family"] == "bcb" else math_answer(item)
    print("GRADE " + json.dumps(output,ensure_ascii=False),flush=True)
