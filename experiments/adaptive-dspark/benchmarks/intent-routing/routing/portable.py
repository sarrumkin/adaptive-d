"""Portable prompt-only action and language features for head routing."""
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys

from decision import Request

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"actions"))
from rules import EXPLICIT_TARGETS, LANG_DIRECTIVE, MIXED, NON_PYTHON, STRUCTURED, instruction

HEAD_FOR_LANGUAGE = {"ru":"gazeta","es":"spanish"}
PYTHON = re.compile(r"\bpython(?:3)?\b|\b(?:питон|пайтон)\w*")
NUMBER = re.compile(r"\b(?:only (?:one |a |the )?(?:number|integer|digits)|number only|digits only)\b"
                    r"|(?:одним числом|только (?:одно )?(?:числ|цифр)|цифрами без)"
                    r"|(?:solo (?:un |el )?número|solo cifras)")
# These output-target forms are also recognized by the historical guarded router.
AS_LANGUAGE = {
    "ru":re.compile(r"\brussian (?:translation|answer|summary|explanation|version)\b|русск(?:ий|ую) (?:перевод|версию)"),
    "es":re.compile(r"\bspanish (?:translation|answer|summary|explanation|version)\b|испанск(?:ий|ую) (?:перевод|версию)"),
}
# An explicit, unrecognized destination takes priority over inference from the input language.
TO_LANGUAGE = re.compile(r"\b(?:answer|respond|reply|write)\b[^.!?\n]{0,32}\b(?:in|using the)\s+\w+"
                         r"|\b(?:responde|contesta|redacta|escribe)\b[^.!?\n]{0,32}\b(?:en|usando el idioma)\s+\w+"
                         r"|\b(?:на\s+языке\s+\w+|на\s+\w+(?:ском|ский|цком|цкий)|по[- ]\w+(?:ски|цки))\b")


class FastTextLanguage:
    """Read one prediction per instruction from a single resident fastText process."""
    def __init__(self, binary, weights):
        self.process = subprocess.Popen([str(binary),"predict-prob",str(weights),"-","1"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf-8",bufsize=1)

    def predict(self, text):
        line = " ".join(text.split())
        if not line:
            return "unknown", 0.
        self.process.stdin.write(line+"\n")
        self.process.stdin.flush()
        result = self.process.stdout.readline()
        if result == "":
            raise RuntimeError(f"fastText closed its prediction stream (exit {self.process.poll()})")
        parts = result.split()
        if not parts:
            return "unknown", 0.
        label,probability = parts
        if not label.startswith("__label__"):
            raise ValueError(f"Unexpected fastText label: {label}")
        return label.removeprefix("__label__"),float(probability)

    def close(self):
        try:
            self.process.stdin.close()
            if self.process.wait(timeout=5) != 0:
                raise RuntimeError("fastText exited with an error")
        finally:
            self.process.stdout.close()
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()


@dataclass(frozen=True)
class Parsed:
    action: str
    format: str
    language: str
    allow_language_detection: bool = False


def parse(prompt, action):
    text = instruction(prompt)
    if MIXED.search(text):
        return Parsed(action,"mixed","unknown")
    if NUMBER.search(text):
        return Parsed(action,"number","none")
    if STRUCTURED.search(text):
        return Parsed(action,"structured","unknown")
    if action == "code":
        supported = PYTHON.search(text) and not NON_PYTHON.search(text)
        return Parsed(action,"code","python" if supported else "unknown")
    named = set()
    residual = text
    for language in HEAD_FOR_LANGUAGE:
        for pattern in (EXPLICIT_TARGETS[language],AS_LANGUAGE[language]):
            if pattern.search(text):
                named.add(language)
            residual = pattern.sub(" ",residual)
    if len(named)>1 or LANG_DIRECTIVE.search(residual) or TO_LANGUAGE.search(residual):
        return Parsed(action,"prose","unknown")
    if named:
        return Parsed(action,"prose",named.pop())
    if action=="translate" or NON_PYTHON.search(text):
        return Parsed(action,"prose","unknown")
    return Parsed(action,"prose","unknown",allow_language_detection=True)


def resolve(prompt, parsed, detector=None, threshold=1.):
    if not parsed.allow_language_detection or detector is None:
        return parsed.language
    language,confidence=detector.predict(instruction(prompt))
    return language if confidence>=threshold else "unknown"


def describe_request(prompt, prompt_length, cap, classify, detector=None, threshold=1.):
    parsed = parse(prompt, classify(prompt))
    language = resolve(prompt, parsed, detector, threshold)
    request = Request(parsed.action,language,parsed.format,prompt_length,cap)
    if parsed.format=="code":
        head = "python" if language=="python" else "stock"
    elif parsed.format=="prose":
        head = HEAD_FOR_LANGUAGE.get(language,"stock")
    else:
        head = "stock"
    allowed = ("stock",head) if head!="stock" else ("stock",)
    simple = "stock" if parsed.action=="math" else head
    return request,allowed,simple
