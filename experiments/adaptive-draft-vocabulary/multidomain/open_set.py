"""Abstain when a requested translation, output language, or code artifact has no matching expert."""
import re
from guarded import AS_LANGUAGE
from quoted import FinalRouter, QUOTED
from router import OUTPUT_LANG, surface

TRANSLATE = re.compile(
    r"\b(?:translate|translation|перев[ео]ди\w*|перевед\w*|перевод\w*|tradu[cz]\w*|traduc\w*)\b"
)
CONVERT_TO_LANGUAGE = re.compile(
    r"\b(?:answer|respond|reply|write)\b[^.!?\n]{0,32}\b(?:in|using the)\s+\w+"
    r"|\b(?:responde|contesta|redacta|escribe)\b[^.!?\n]{0,32}\b(?:en|usando el idioma)\s+\w+"
    r"|\b(?:на\s+языке\s+\w+|на\s+\w+(?:ском|ский|цком|цкий)|по[- ]\w+(?:ски|цки))\b"
)
CODE_REQUEST = re.compile(
    r"\b(?:напиш\w*|сделай|реализ\w*|верни|создай|нуж\w*|состав\w*|дай|write|provide|"
    r"return|implement|create|generate|give|devuelve|implementa|escribe|crea|genera|dame)\b"
    r"[^.!?\n]{0,85}\b(?:функци\w*|скрипт\w*|подпрограмм\w*|программ[ауы]|процедур\w*|"
    r"function|script|procedure|program|funci[oó]n|programa|procedimiento)\b"
)
# Within a programming instruction, incidental names inside fenced or quoted input are already masked.
PYTHON_NAME = re.compile(r"\bpython(?:3)?\b|\b(?:питон|пайтон)\w*")

class CapabilityRouter(FinalRouter):
    def predict(self, prompt, method):
        if method != "open":
            return super().predict(prompt, method)
        candidate = super().predict(prompt, "quoted")
        if candidate == "stock":
            return candidate
        _, instruction = surface(QUOTED.sub(" ", prompt))
        if CODE_REQUEST.search(instruction):
            if candidate != "python" or not PYTHON_NAME.search(instruction):
                return "stock"
        if candidate == "python":
            return candidate
        if TRANSLATE.search(instruction) or CONVERT_TO_LANGUAGE.search(instruction):
            named = {head for head, pattern in OUTPUT_LANG.items() if pattern.search(instruction)}
            named.update(head for head, pattern in AS_LANGUAGE.items() if pattern.search(instruction))
            if named != {candidate}:
                return "stock"
        return candidate
