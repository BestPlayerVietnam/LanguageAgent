"""Check the native executable from a working directory without project files."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli", type=Path)
    parser.add_argument("--dictionary", type=Path)
    args = parser.parse_args()
    text = "«Нейронные сети» и USB-C.".encode("utf-8")
    command = [str(args.cli.resolve()), "analyze", "--mode", "full"]
    expected = "builtin"
    if args.dictionary:
        command.extend(["--dictionary", str(args.dictionary.resolve())])
        expected = "dialing"
    with TemporaryDirectory() as cwd:
        run = subprocess.run(command, cwd=cwd, input=text, capture_output=True, timeout=60, check=True)
    result = json.loads(run.stdout)
    if result["lemmatizer"] != expected or result["offset_unit"] != "utf8_bytes":
        raise SystemExit("Unexpected analysis mode or offset unit")
    mentions = result["mentions"]
    if not mentions or any(text[m["start"]:m["end"]].decode("utf-8") != m["surface"] for m in mentions):
        raise SystemExit("Mentions do not match the source")
    if expected == "dialing" and not any(m["kind"] == "phrase" and m["normalized"] == "нейронная сеть"
                                        for m in mentions):
        raise SystemExit("Dialing did not normalize the Russian phrase")
    print(f"{expected}: {len(mentions)} mentions with verified UTF-8 ranges")


if __name__ == "__main__":
    main()
