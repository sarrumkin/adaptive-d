import unittest
try:
    from quality import code_syntax, last_number, normalize, score
except ModuleNotFoundError as e:
    if e.name not in ("sacrebleu", "tokenizers"):
        raise
    raise unittest.SkipTest("Optional task diagnostics require sacrebleu and tokenizers")


class Quality(unittest.TestCase):
    def test_extract(self):
        for text, value in [("115 − 13 = 102.", 102), ("−2", -2), ("3,700", 3700),
                            ("1 020", 1020), ("42.0", 42), ("0.002", None), ("答えは6。", 6),
                            ("нет числа", None), ("12,5", None)]:
            self.assertEqual(value, last_number(text))
        self.assertEqual(normalize(" «Город   Москва.» "), normalize("город Москва"))

    def test_cutoff(self):
        self.assertFalse(score(dict(family="math", stop="limit"), None, "20", "20")["correct"])
        self.assertTrue(score(dict(family="math", stop="eos"), None, "20", "20")["correct"])

    def test_no_execution(self):
        self.assertTrue(code_syntax("def g():\n  raise ValueError()", "g", True))
        self.assertFalse(code_syntax("def g():", "g", True))
        self.assertFalse(code_syntax("def h(): pass", "g", True))
        self.assertTrue(code_syntax("function g() {} throw Error('unreachable')", "g", False))
        self.assertFalse(code_syntax("function g(){", "g", False))
        self.assertFalse(code_syntax("function h(){}", "g", False))
