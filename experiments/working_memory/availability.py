"""Verify the rare case of a completed note that overflows when re-encoded."""
import os
from pathlib import Path
from .run import ROOT,b,policy


def main():
    from transformers import AutoTokenizer
    for model in b.MODELS:
        p = ROOT/model
        rows = b.read(p/"answers.json")["predictions"]
        total = b.read(p/"audit.json")["totals"]
        extra = total.get("notes_missing",0)-sum(
            r["second"] is not None and not r["notes"] for r in rows)
        if not extra:
            continue
        tok = AutoTokenizer.from_pretrained(Path(os.environ["LA_MODELS"])/model,
                                             local_files_only=True,trust_remote_code=False)
        render = policy.Renderer(tok)
        z = {r["id"]:n for r in rows if (n:=len(render.enc(r["notes"])))>policy.SIZE}
        if len(z)!=extra or any(r["answers"]["notes"]!=r["answers"]["silent"]
                                for r in rows if r["id"] in z):
            raise ValueError("Overflow does not match the recorded mask")
        b.save(p/"overflow.json",dict(answers=b.sha(p/"answers.json"),lengths=z))


if __name__=="__main__":
    main()
