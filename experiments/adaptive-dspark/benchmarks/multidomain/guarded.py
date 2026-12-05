"""A conservative capability router with an independent, pretrained language detector."""
import ctypes
from pathlib import Path
import re
from router import EXPLAIN, HEADS, IMPLEMENT, OUTPUT_LANG, PYTHON, STOCK_FORMAT, Router, surface
NEW_METHOD="guarded"
STRUCTURED=re.compile(r"\b(?:json|yaml|csv|xml|sql|typescript|javascript|kotlin|rust|ruby|java|swift|scala|golang|csharp|html)\b|\bc\+\+|\bc#|(?:только|лишь|одними|ответ|итог)\s+(?:одно\s+)?(?:цифрами|число\b)|числ(?:о|ом) без|цифрами без|solo (?:el resultado numérico|cifras)|digits only|numeric answer only|markdown table|в виде таблицы")
AS_LANGUAGE={
 "gazeta":re.compile(r"\brussian (?:translation|answer|summary|explanation|version)\b|русск(?:ий|ую) (?:перевод|версию)"),
 "spanish":re.compile(r"\bspanish (?:translation|answer|summary|explanation|version)\b|испанск(?:ий|ую) (?:перевод|версию)")}
class GuardedRouter(Router):
    def __init__(self,path=None,library=None):
        super().__init__(path)
        self.score_language=None
        if library and Path(library).is_file():
            score=ctypes.CDLL(str(Path(library).resolve())).ds_language_score
            score.argtypes=[ctypes.c_char_p,ctypes.c_char_p];score.restype=ctypes.c_double
            self.score_language=score
    def predict(self,prompt,method):
        if method!=NEW_METHOD:return super().predict(prompt,method)
        raw,text=surface(prompt)
        whole=prompt.lstrip().casefold()
        code_prefix=bool(re.match(r"(?:(?:from|import) [^\n]+\n\s*)*def\s+\w+\s*\(",whole))
        prose=bool(EXPLAIN.search(text))
        if code_prefix:return "python"
        if STRUCTURED.search(text) and (not prose or re.search(r"only|только|лишь|solo|únicamente",text)):return "stock"
        if not prose and (STOCK_FORMAT.search(text) or "=>" in text):return "stock"
        if not prose and PYTHON.search(text) and IMPLEMENT.search(text):return "python"
        langs={h for h,r in OUTPUT_LANG.items() if r.search(text)}
        langs.update(h for h,r in AS_LANGUAGE.items() if r.search(text))
        if langs:return next(iter(langs)) if len(langs)==1 else "stock"
        if not self.score_language:return "stock"
        # Text classification is restricted to the two installed natural-language experts.
        for head,tag in (("gazeta",b"ru"),("spanish",b"es")):
            if self.score_language(text.encode(),tag)>=.85:return head
        return "stock"
