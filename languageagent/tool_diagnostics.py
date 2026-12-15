"""Corpus diagnostics, entirely local. Outputs contain counts and digests only."""

import argparse
from pathlib import Path

from .corpus import read, save, split
from .evidence import nlp_batch
from .klan import benchmark
from .task import micro, public, score


def diagnostics(data, lab, fact, cli, python):
    metrics = {"scope": "train_only_without_llm", "inputs": {}}
    for key, path in [("ruserrc", data), ("inscriptor", lab), ("factrueval", fact)]:
        docs = split(path, "train", "ner")
        manifest = read(path / "manifest.json")
        if (
            manifest.get("dataset", "ruserrc") != key
            or not docs
            or any(not d.get("ner_ok", True) for d in docs)
        ):
            raise ValueError("Check task or projection")
        metrics["inputs"][key] = {
            "docs": len(docs),
            "train_sha256": manifest["splits"]["train"]["sha256"],
        }
        if key != "factrueval":
            checks = benchmark(cli, docs)
            checks.pop("ids")
            metrics[key] = {"klan": checks}
        else:
            rows = nlp_batch(
                python, "russian_entities", [public(d, "ner") for d in docs]
            )
            scores = []
            unaligned = 0
            for doc, row in zip(docs, rows, strict=True):
                predicted = [
                    (x["token_start"], x["token_end"])
                    for x in row
                    if x["token_start"] is not None and x["token_end"] is not None
                ]
                bad = len(row) - len(predicted)
                unaligned += bad
                scores.append(
                    {"score": score([tuple(t) for t in doc["terms"]], predicted, bad)}
                )
            metrics[key] = {
                "slovnet_untyped_envelopes": micro(scores),
                "unaligned_counted_as_fp": unaligned,
                "docs_with_predictions": sum(bool(r) for r in rows),
            }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--lab", type=Path, default=Path("data/external/inscriptor/fold-text_797561")
    )
    parser.add_argument("--fact", type=Path, default=Path("data/external/factrueval"))
    for key in ("klan", "python", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    save(args.out, diagnostics(args.data, args.lab, args.fact, args.klan, args.python))


if __name__ == "__main__":
    main()
