"""CPU-only language, tokenizer, and grammar checks. Never load a target label."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path

from experiments.term_v3 import compat as old, memory, protocol, run, study
from experiments.term_v3.branches import Panel, MODES, ORDERS
from . import codec


def cardinality(ebnf):
    """Count complete paths in an acyclic grammar, without materializing outputs."""
    lines = ebnf.splitlines()
    counts = {}
    for line in lines[1:] + lines[:1]:
        name, rhs = line.split(" ::= ", 1)
        n = 0
        for opt in rhs.split(" | "):
            _, end = json.JSONDecoder().raw_decode(opt)
            n += counts[opt[end+1:]] if end < len(opt) else 1
        counts[name] = n
    return counts["root"]


@lru_cache(maxsize=None)
def shape(spans):
    """Translation affects token numbers only. Check both cardinalities for every pivot."""
    for j in range(len(spans)):
        panel = Panel(spans, j)
        pairs = set()
        for mode in (*MODES, "single"):
            before, after = codec.source_grammar(panel, mode), codec.grammar(panel, mode)
            if cardinality(after) != cardinality(before):
                raise ValueError(f"Different sizes: {panel} {mode}")
            pairs.add((before, after))
        if any(len({pair[i] for pair in pairs}) != len(pairs) for i in (0, 1)):
            raise ValueError(f"Different query deduplication: {panel}")


def train(model):
    views, cache = run.v2.get_inputs()
    base = run.v2.PARENT / model
    if len(views) != 79:
        raise ValueError("Missing pilot inputs")
    for idx, view in enumerate(views):
        refs, sets = run.v2.p.prepare(view, cache, lambda ref: run.read(base/"raw"/(ref+".json")))
        if refs != run.read(base/"rows"/f"{idx:03d}.json")["refs"]["full"][:2]:
            raise ValueError("Draft mismatch")
        yield view, sets["pool"]


def check(model, full):
    import xgrammar as xgr
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(Path(os.environ["LA_MODELS"])/model, local_files_only=True)
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok), max_threads=1)
    pairs = scripts = groups_seen = pivots = max_size = 0
    examples = []
    for view, groups in old.inputs():
        examples.extend((view, groups, g) for g in groups)
    if full:
        catalogs = [(v, groups, g) for v, groups in train(model) for g in groups]
        examples.append(max(catalogs, key=lambda x: len(x[2])))
        for v, groups, g in catalogs:
            groups_seen += 1
            pivots += len(g)
            shape(tuple((x.lo-g[0].lo, x.hi-g[0].lo) for x in g))
        print("LANGUAGES", model, groups_seen, pivots, shape.cache_info(), flush=True)
    for view, groups, group in examples:
        cat = tuple((x.lo, x.hi) for x in group)
        max_size = max(max_size, len(cat))
        table = memory.build(view["id"], groups)
        for j in range(len(group)):
            panel = Panel(cat, j)
            for mode in ("single", *MODES):
                if j and mode in ("single", "free"):
                    continue
                compiled = compiler.compile_grammar(codec.grammar(panel, mode))
                for choice in (None, cat[j]):
                    matcher = xgr.GrammarMatcher(compiled)
                    seq = []
                    for i in codec.positions(panel):
                        tag = ("O" if choice is None or not choice[0] <= i < choice[1]
                               else "B" if i == choice[0] else "I")
                        seq.append(f"{i+1} " + (tag if mode == "single" else "O" + tag))
                    raw = " ".join(seq)
                    codec.decode(panel, raw, mode, "NY")
                    payload = json.dumps({"out": raw}, separators=(",", ":"))
                    for token in tok.encode(payload, add_special_tokens=False):
                        if not matcher.accept_token(token):
                            raise ValueError("XGrammar rejected a valid token")
                    if not matcher.is_completed():
                        raise ValueError("Incomplete BIO serialization")
                    scripts += 1
            if j == 0:
                for (_, _, mode, _), source in study.variants(view, panel, table):
                    target = codec.convert(source, panel, mode)
                    a, b = [len(old.rendered(tok, q)) for q in (source, target)]
                    if a != b or a + run.v2.MAX_OUT > 32768:
                        raise ValueError(f"Length mismatch {model} {mode}: {a} versus {b}")
                    pairs += 1
    print("CHECKED", model, "matched", pairs, "grammar", scripts, "largest", max_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model", choices=run.MODELS)
    args = parser.parse_args()
    for name in ([args.model] if args.model else run.MODELS):
        check(name, args.train)
