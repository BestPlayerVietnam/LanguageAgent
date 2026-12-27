"""CPU-only tokenizer and XGrammar checks. No target labels and no weights."""
import argparse
import json
import os
from pathlib import Path

from . import memory, protocol, study
from .branches import Panel
from .run import MODELS, synthetic, v2


def inputs():
    yield synthetic()
    # Synthetic long offsets cover 1, 2 and 3 digits without using a gold span.
    doc = dict(id="long-synthetic", tokens=["люменит"] * 122)
    yield doc, v2.p.catalog(doc, [(0, 3), (10, 11), (100, 103)],
                            [(1, 4), (104, 106)], [(2, 6), (98, 102)])


def rendered(tok, q):
    template = tok.apply_chat_template(q["messages"], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=False)
    return list(template if isinstance(template, list) else template["input_ids"])


def verify(tok, groups, view, compiler, xgr):
    checks = scripts = 0
    table = memory.build(view["id"], groups)
    for group in groups:
        catalog = tuple((x.lo, x.hi) for x in group)
        for pivot in range(len(group)):
            panel = Panel(catalog, pivot)
            qs = protocol.editors(view, panel, "NY")
            for mode in ("single", "free", "anchor", "linked"):
                grammar = qs[mode, "?"]["grammar"]
                compiled = compiler.compile_grammar(grammar)
                for position in range(-1, len(group)):
                    def response(i):
                        if mode == "single":
                            return "Y" if i == position else "N"
                        return "YY" if i == position else "NN"
                    raw = " ".join(f"{i+1} {response(i)}" for i in range(len(group)))
                    encoded = json.dumps({"out": raw}, separators=(",", ":"))
                    matcher = xgr.GrammarMatcher(compiled)
                    for token in tok.encode(encoded, add_special_tokens=False):
                        if not matcher.accept_token(token):
                            raise ValueError(f"Unrepresentable output at {mode} {pivot}")
                    if not matcher.is_completed():
                        raise ValueError("Incomplete tokenized response")
                    scripts += 1
            for order in study.ORDERS:
                for (mode, bit), query in protocol.editors(view, panel, order).items():
                    if not (mode == "single" or (mode == "linked" and bit == "?")):
                        continue
                    blocks = table.scoped(catalog) if mode == "linked" else table.blocks
                    ids = [rendered(tok, memory.insert(query, block)) for block in blocks.values()]
                    if (len(set(map(len, ids[1:]))) != 1 or len(ids[0]) >= len(ids[1])
                            or len(ids[1]) + v2.MAX_OUT > 32768):
                        raise ValueError("Unmatched lengths or oversized sequence")
                    checks += 1
    return checks, scripts


def train_check(tok, model):
    """Measure PRE queries at every possible pivot, without choosing one."""
    views, cache = v2.get_inputs()
    documents = matched = pairs = changed = unchanged = groups_seen = peak = 0
    root = v2.PARENT / model
    if len(views) != 79:
        raise ValueError("Unexpected train input count")
    for i, view in enumerate(views):
        parent = v2.read(root / "rows" / f"{i:03d}.json")
        refs, grids = v2.p.prepare(view, cache, lambda ref: v2.read(root / "raw" / (ref + ".json")))
        if grids is None or refs != parent["refs"]["full"][:2] or parent["id"] != view["id"]:
            raise ValueError("Invalid upstream drafts")
        groups = grids["pool"]
        table = memory.build(view["id"], groups)
        pairs += len(table.permutation)
        changed += table.changed
        unchanged += table.changed == 0
        documents += 1
        groups_seen += len(groups)
        for group in groups:
            spans = tuple((x.lo, x.hi) for x in group)
            blocks = table.scoped(spans)
            for pivot in range(len(group)):
                q = protocol.editors(view, Panel(spans, pivot), "NY")["linked", "?"]
                sizes = [len(rendered(tok, memory.insert(q, block))) for block in blocks.values()]
                if (len(set(sizes[1:])) != 1 or sizes[0] >= sizes[1]
                        or sizes[1] + v2.MAX_OUT > v2.config(model)["max_model_len"]):
                    raise ValueError(f"Unmatched or oversized input: {model} {i} {sizes}")
                matched += 1
                peak = max(peak, sizes[1])
    return dict(documents=documents, groups=groups_seen, matched=matched, peak=peak,
                pairs=pairs, changed=changed, unchanged_docs=unchanged)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Also check complete V1 train catalogs")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    import xgrammar as xgr
    for model in MODELS:
        tok = AutoTokenizer.from_pretrained(Path(os.environ["LA_MODELS"]) / model,
                                            local_files_only=True)
        info = xgr.TokenizerInfo.from_huggingface(tok)
        compiler = xgr.GrammarCompiler(info, max_threads=1)
        counts = [verify(tok, groups, view, compiler, xgr) for view, groups in inputs()]
        print("SYNTHETIC", model, "matched", sum(n for n, _ in counts),
              "grammar", sum(n for _, n in counts), flush=True)
        if args.train:
            print("TRAIN INPUTS ONLY", model, train_check(tok, model), flush=True)


if __name__ == "__main__":
    main()
