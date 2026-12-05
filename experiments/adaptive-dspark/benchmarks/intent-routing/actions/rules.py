"""Portable action classifier and shared conservative output-format parser."""
import re

LABELS = ("code", "explain", "math", "translate", "other")
QUOTED = re.compile(r'```.*?```|`[^`]*`|«[^»]*»|“[^”]*”|"[^"]*"|‘[^’]*’', re.S)
TRANSLATION = re.compile(r'translat|into (?:russian|spanish)|переве[дс]|перевод|traduc|traduz|tradu[ciz]')
PROGRAM = re.compile(r'\b(?:python|javascript|typescript|función|código|script|function|program|code|implementation)\b|функци|код\b|скрипт|реализац|программ[ауы]|\bdef\s+\w+\(')
EXPLAIN = re.compile(r'explain|what (?:does|will)|walk me through|explica|qué (?:hace|devuelve)|объясн|поясн|что (?:делает|верн[её]т)|словами')
WRITE = re.compile(r'write|implement|complete|return|give|provide|change|fix|add|escribe|implementa|crea|devuelve|corrige|напиш|реализ|верни|исправ|создай|нужна|дополн')
MATH = re.compile(r'calcul|solve|how (?:many|much|long)|compute|find the|evaluate|prove|what is the (?:sum|total|product)|cu[aá]nt|resuel|halla|demuestra|сколько|вычисл|посчитай|реши|найди|докаж|только числ|числом|цифрами|計算|数値')
EXPLICIT_TARGETS = {
    'ru': re.compile(r'\b(?:in|into|to) russian\b|(?:al|en) ruso\b|на русск|по-русски'),
    'es': re.compile(r'\b(?:in|into|to) spanish\b|(?:al|en) español\b|на испанск|по-испански'),
}
LANG_DIRECTIVE = re.compile(r'\b(?:in|into|to)\s+(?:english|german|french|japanese|arabic|polish|italian|portuguese|korean|dutch|greek|welsh|swahili)\b|\b(?:al|en) (?:inglés|francés|alemán|italiano|japonés|árabe|griego)\b|на\s+\w+(?:ском|ский|цком|цкий)\b|по-\w+(?:ски|цки)\b')
STRUCTURED = re.compile(r'\b(?:json|yaml|csv|xml|sql|true or false)\b|only (?:one |a |the )?(?:number|integer|digits)|number only|только (?:одно )?(?:числ|цифр)|одним числом|solo (?:un |el )?número')
MIXED = re.compile(r'two (?:separate |independent )?(?:answers|deliverables)|both .+ and .+|dos (?:resultados|respuestas|entregables)|два (?:отдельных |независимых )?(?:ответа|результата)|два отдельных блока', re.S)
NON_PYTHON = re.compile(r'\b(?:javascript|typescript|rust|java|ruby|pascal|scala|swift|haskell|julia|lua|kotlin|go|ocaml|elixir|bash|perl|r)\b|c\+\+')
SPANISH = re.compile(r'[¿¡ñ]|\b(?:una|cómo|para|por|qué|del|dame|escribe|explica|redacta|cuenta|quiero|puedes|necesito|esta|traduce)\b')
CYRILLIC = re.compile(r'[а-яё]{2}', re.I)


def instruction(prompt):
    return QUOTED.sub(' ', prompt).split('\n\n', 1)[0].casefold()


def predict(prompt):
    text = instruction(prompt)
    if TRANSLATION.search(text):
        return "translate"
    if PROGRAM.search(text):
        if EXPLAIN.search(text):
            return "explain"
        if WRITE.search(text) or 'def ' in text or 'function ' in text:
            return "code"
    return "math" if MATH.search(text) else "other"


def head_for(prompt, action):
    text = instruction(prompt)
    if STRUCTURED.search(text) or MIXED.search(text):
        return "stock"
    if action == "code":
        return "python" if re.search(r'\bpython\b|питон', text) and not NON_PYTHON.search(text) else "stock"
    if action == "math":
        return "stock"
    targets = [k for k, pattern in EXPLICIT_TARGETS.items() if pattern.search(text)]
    residual = text
    for pattern in EXPLICIT_TARGETS.values():
        residual = pattern.sub('', residual)
    if len(targets) > 1 or LANG_DIRECTIVE.search(residual):
        return "stock"
    if targets:
        return {"ru":"gazeta","es":"spanish"}[targets[0]]
    if action == "translate" or NON_PYTHON.search(text):
        return "stock"
    if CYRILLIC.search(text):
        return "gazeta"
    return "spanish" if SPANISH.search(text) else "stock"
