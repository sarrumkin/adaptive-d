"""Check the frozen examples for the generated pure-Python functions."""
import ast
import builtins
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys

DATA = Path(__file__).resolve().parents[2] / "benchmarks" / "free-generation"
BUILTINS = ("abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int",
            "isinstance", "len", "list", "map", "max", "min", "range", "reversed", "round",
            "set", "slice", "sorted", "str", "sum", "tuple", "zip")
METHODS = {"append", "casefold", "count", "extend", "get", "index", "islower", "isupper", "items",
           "join", "keys", "lower", "pop", "reverse", "setdefault", "sort", "split", "strip",
           "upper", "values", "add"}
STATEMENTS = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.AnnAssign,
              ast.AugAssign, ast.For, ast.While, ast.If, ast.Return, ast.Break, ast.Continue,
              ast.Pass, ast.Expr)
EXPRESSIONS = (ast.expr_context, ast.operator, ast.boolop, ast.cmpop, ast.unaryop, ast.Name,
               ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Subscript,
               ast.Slice, ast.Attribute, ast.Call, ast.keyword, ast.List, ast.Tuple, ast.Dict,
               ast.Set, ast.IfExp, ast.comprehension, ast.DictComp, ast.ListComp, ast.SetComp,
               ast.GeneratorExp, ast.Lambda, ast.Starred)

def check_one(item):
    sys.setrecursionlimit(450)
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    code = item["text"].strip()
    fence = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```",code,re.S)
    fenced = fence is not None
    if fenced:
        code = fence.group(1)
    try:
        tree=ast.parse(code)
    except SyntaxError as e:
        return dict(status="syntax_error",detail=e.msg,passed=0,fenced=fenced)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!=item["id"]:
        return dict(status="wrong_definition",passed=0,fenced=fenced)
    definition=tree.body[0]
    for node in ast.walk(tree):
        if not isinstance(node,STATEMENTS+EXPRESSIONS):
            return dict(status="unsupported_syntax",detail=type(node).__name__,fenced=fenced)
        if isinstance(node,ast.FunctionDef) and (node is not definition or node.decorator_list):
            return dict(status="unsupported_function",fenced=fenced)
        if isinstance(node,ast.Name) and node.id.startswith("__"):
            return dict(status="unsupported_name",fenced=fenced)
        if isinstance(node,ast.Attribute) and node.attr not in METHODS:
            return dict(status="unsupported_method",detail=node.attr,fenced=fenced)
    scope={"__builtins__":{n:getattr(builtins,n) for n in BUILTINS}}
    try:
        exec(compile(tree,"<sample>","exec"),scope)
    except Exception as e:
        return dict(status="definition_error",detail=type(e).__name__,passed=0,fenced=fenced)
    cases=[]
    for args,expected in item["cases"]:
        try:
            actual=scope[item["id"]](*args)
            # JSON examples contain only dict/list/string/integer results; sequence types matter.
            ok=(type(actual) is type(expected) and actual==expected)
            cases.append(dict(ok=ok,**({} if ok else {"actual":repr(actual)[:250],"expected":expected})))
        except Exception as e:
            cases.append(dict(ok=False,error=type(e).__name__))
    return dict(status="executed",fenced=fenced,passed=sum(c["ok"] for c in cases),cases=cases)

def evaluate(data):
    cases={i["id"]:i["cases"] for b in json.loads((DATA/"inputs.json").read_bytes()) for i in b["items"] if i["task"]=="python"}
    answers={}
    for line in (data/"rows.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r["task"]!="python":continue
        sha=hashlib.sha256(r["text"].encode()).hexdigest()
        key=r["id"]+"/"+sha
        if key not in answers:
            payload=dict(id=r["id"],text=r["text"],cases=cases[r["id"]])
            try:
                reply=subprocess.run([sys.executable,"-I","-S",str(Path(__file__).resolve()),"one"],
                                     input=json.dumps(payload),capture_output=True,text=True,timeout=4)
                result=json.loads(reply.stdout) if reply.returncode==0 else dict(status="process_error",passed=0)
            except subprocess.TimeoutExpired:
                result=dict(status="timeout",passed=0)
            answers[key]={"modes":[],"id":r["id"],"result":result}
        answers[key]["modes"].append(r["mode"])
    return answers

if __name__=="__main__":
    if sys.argv[1:] == ["one"]:
        print(json.dumps(check_one(json.load(sys.stdin))))
    else:
        folder=Path(sys.argv[1]) if len(sys.argv)>1 else DATA/"data"
        print(json.dumps(evaluate(folder),ensure_ascii=False,indent=2))
