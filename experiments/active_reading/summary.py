"""Public numerical appendix. Only aggregate values, never questions or texts."""
from pathlib import Path
import json
from .data import ROOT,b
from .russian_data import DEST
from .explain import study


def aggregate(path):
    s = b.read(path/"scores.json")
    transitions = study(path)
    audit = {m:b.read(path/m/"audit.json") for m in b.MODELS}
    for model,x in audit.items():
        usage = s["usage"][model]
        if (x["model"]!=model or x["matched"]!=192 or
            x["physical"]!=sum(o["logical"] for o in usage.values()) or
            x["invalid"]!=sum(o["invalid"] for o in usage.values())):
            raise ValueError("Mismatched audit")
    if path==DEST:
        from .extraction import trace
        transitions["extractability"] = trace()
    return dict(results=s,diagnostics=transitions,audit=audit)


if __name__=="__main__":
    for directory,key in ((ROOT,"reading"),(DEST,"search")):
        if not (directory/"scores.json").exists():
            continue
        data = aggregate(directory)
        out = Path("docs")/f"active-{key}-scores.json"
        serialized = json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"
        if out.exists() and out.read_text(encoding="utf-8")!=serialized:
            raise ValueError("Refusing to overwrite a different summary")
        if not out.exists():
            out.write_text(serialized,encoding="utf-8",newline="\n")
        print(out,b.sha(out))
