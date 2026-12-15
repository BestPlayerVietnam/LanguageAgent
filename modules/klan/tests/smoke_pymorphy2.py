"""Exercise the Python bridge and native KLAN with an installed Russian dictionary."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from pymorphy2 import MorphAnalyzer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli", type=Path)
    args = parser.parse_args()
    bridge = Path(__file__).resolve().parents[1] / "tools" / "pymorphy2_cli.py"
    text = "Стали. Нейронные сети. Свёрточными нейронными сетями.\r\nUSB-C".encode()
    with TemporaryDirectory() as directory:
        completed = subprocess.run([sys.executable, "-B", str(bridge), str(args.cli.resolve())],
                                   input=text, capture_output=True, cwd=directory, check=True, timeout=60)
    data = json.loads(completed.stdout)
    assert data["lemmatizer"] == "pymorphy2" and data["offset_unit"] == "utf8_bytes"
    mentions = data["mentions"]
    assert all(text[row["start"]:row["end"]].decode() == row["surface"] for row in mentions)
    assert all("." not in row["surface"] for row in mentions if row["kind"] == "phrase")
    word = next(row for row in mentions if row["surface"] == "Стали")
    parses = MorphAnalyzer(lang="ru").parse("стали")
    assert len(parses) > 1
    assert [row["norm"] for row in word["variants"]] == [parse.normal_form for parse in parses]
    phrases = {row["surface"]: (row["normalized"], row["rule_id"]) for row in mentions if row["kind"] == "phrase"}
    assert phrases["Нейронные сети"] == ("нейронная сеть", 2)
    assert phrases["Свёрточными нейронными сетями"] == ("свёрточная нейронная сеть", 20)
    print("pymorphy2: all variants, phrase agreement and UTF-8 ranges verified")


if __name__ == "__main__":
    main()
