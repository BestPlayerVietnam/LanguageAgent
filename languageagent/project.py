"""One reproducible entry point. Setup, checks and dry runs cannot call a paid API."""

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from . import corpus
from .budget import GRAPH_ARMS, TOOL_ARMS, load_plan
from .checkout import git_environment
from .datasets import SOURCES as CORPORA
from .datasets import prepare
from .evidence import SOURCES, Examples, nlp_batch
from .klan import klan_batch
from .optimize import ARMS
from .task import public

ROOT = Path(__file__).resolve().parents[1]
TERM_RUNS = {"terms", "terms-pilot"}
PAID = {"pilot", "tools", "graph", *TERM_RUNS}


def settings(path=None, *, terms=False):
    with (ROOT / "configs/project.toml").open("rb") as f:
        config = tomllib.load(f)
    if path and (Path(path).is_file() or Path(path) != Path("configs/local.toml")):
        with Path(path).open("rb") as f:
            overrides = tomllib.load(f)
        for section, values in overrides.items():
            if section not in config or type(values) is not dict:
                raise ValueError("Unsupported configuration section")
            for k, v in values.items():
                if k not in config[section] or type(v) is not type(config[section][k]):
                    raise ValueError(
                        f"Unknown option or type mismatch under [{section}]"
                    )
                config[section][k] = v
    route = config["route"]
    if not re.fullmatch("[A-Z_][A-Z0-9_]*", route["key_env"]) or not route[
        "key_env"
    ].endswith("_API_KEY"):
        raise ValueError(
            "key_env must name a credential environment variable ending in _API_KEY"
        )
    if any(
        not re.fullmatch(r"[\w.:-]+/[\w.:-]+", route[k]) for k in ("model", "provider")
    ):
        raise ValueError("Specify a pinned model and provider")
    exp, tools, graph = config["experiment"], config["tools"], config["graph"]
    if not exp["candidate_scenarios"] or any(
        type(n) is not int or n < 0 for n in exp["candidate_scenarios"]
    ):
        raise ValueError("Candidate scenarios must be nonnegative counts")
    if exp["task"] not in ("ner", "re") or tools["method"] not in (
        "single",
        "critic",
        "consensus",
    ):
        raise ValueError("Invalid extraction setting")
    if (
        tools["source"] not in tools["menu"]
        or any(k not in SOURCES for k in tools["menu"])
        or len(set(tools["menu"])) != len(tools["menu"])
    ):
        raise ValueError("Invalid tool menu")
    if tools["corpus"] not in ("ruserrc", "inscriptor", "factrueval"):
        raise ValueError("Unknown corpus")
    if (
        min(
            exp["train"],
            exp["validation"],
            exp["application"],
            exp["steps"],
            graph["rounds"],
            graph["repeats"],
            tools["examples"],
            tools["count"],
        )
        < 1
        or min(tools["offset"], tools["diversity_pool"]) < 0
    ):
        raise ValueError("Invalid development subset or optimization settings")
    if config["klan"]["morphology"] not in ("builtin", "dialing", "pymorphy2"):
        raise ValueError("Unknown KLAN profile")
    if tools["corpus"] == "inscriptor" and "examples" in tools["menu"]:
        raise ValueError(
            "No independent training article. Use configs/lab.toml or exclude examples."
        )
    if bool(tools["arm"]) != bool(tools["frozen_run"]):
        raise ValueError("Set both arm and frozen_run")
    if terms:
        return config
    limits = config["limits"]
    for key, arms in (("baseline", ARMS), ("graph", GRAPH_ARMS), ("tools", TOOL_ARMS)):
        load_plan(limits[key], arms, limits["calls"], limits["usd"])
    return config


def configure_klan(cfg):
    morph = cfg["morphology"]
    if morph == "dialing" and not (cfg["executable"] and cfg["dictionary"]):
        raise ValueError(
            "Dialing requires the matching executable and dictionary directory"
        )
    cli = (
        Path(cfg["executable"])
        if cfg["executable"]
        else Path(os.environ["LA_BUILD"]) / "Release/klan_cli.exe"
    )
    if not cli.is_file():
        raise FileNotFoundError(
            "KLAN not built. Run Start.cmd or check the local override."
        )
    os.environ["LANGUAGEAGENT_KLAN"] = str(cli.resolve())
    os.environ["LANGUAGEAGENT_LEMMATIZER"] = morph
    os.environ.pop("LANGUAGEAGENT_DICTIONARY", None)
    if cfg["dictionary"]:
        if morph != "dialing":
            raise ValueError("A Dialing dictionary cannot be used in builtin mode")
        os.environ["LANGUAGEAGENT_DICTIONARY"] = str(Path(cfg["dictionary"]).resolve())
    return cli


def command(module, args, *, key=None, quiet=False):
    env = {k: v for k, v in os.environ.items() if not k.upper().endswith("_API_KEY")}
    env.pop("OPENROUTER_API_KEY", None)
    if key:
        env[
            "ROUTERAI_API_KEY"
            if module == "languageagent.term_experiment"
            else "OPENROUTER_API_KEY"
        ] = key
    return subprocess.run(
        [sys.executable, "-B", "-m", module, *map(str, args)],
        env=env,
        cwd=ROOT,
        stdout=subprocess.PIPE if quiet else None,
        check=True,
    ).stdout


def paths(data):
    return {
        "ruserrc": data,
        "factrueval": data / "external/factrueval",
        "inscriptor": data / "external/inscriptor/fold-text_797561",
    }


def prepare_data(data, refresh):
    for name, path in paths(data).items():
        if not refresh and (path / "manifest.json").is_file():
            continue
        print("Preparing", name, flush=True)
        if name == "ruserrc":
            command("languageagent", ["prepare", "--data", data])
        else:
            folder = data / "external"
            prepare(
                name,
                folder / "raw" / CORPORA[name]["file"],
                folder / name,
                download=True,
            )


def doctor(data, cli, nlp):
    from .aflow import load_aflow
    from .retrieval import diversity_routines
    from .revision import SAMPLES, consensus
    from .workflow import load_workflow

    commits = corpus.read(ROOT / "configs/upstream.json")
    for module, item in commits.items():
        repo = ROOT / "modules" / module
        actual = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            env=git_environment(),
        ).strip()
        if actual != item["commit"]:
            raise RuntimeError(f"Wrong {module} revision")
    if version("gepa") != "0.1.4":
        raise RuntimeError("Unexpected GEPA")
    load_workflow(ROOT / "modules/ouroboros")
    load_aflow()
    diversity_routines()
    if consensus([{"items": [[0, 1]]} for _ in range(SAMPLES)]) != [[0, 1]]:
        raise RuntimeError("NER upstream voting failed")
    for name, path in paths(data).items():
        rows = corpus.split(path, "train", "ner")
        print(f"{name} / train: {len(rows)}")
    doc = corpus.split(data, "train", "ner", 1)[0]
    view = public(doc, "ner")
    Examples(data, "ner", 3, exclude=[doc])(view)
    groups, meta = klan_batch(
        cli, [public(d, "ner") for d in corpus.split(data, "train", "ner")]
    )
    phrases = sum(len(row["phrase"]) for row in groups.values())
    print("KLAN", meta["lemmatizer"], "phrases:", phrases)
    if not phrases and meta["lemmatizer"] != "builtin":
        raise RuntimeError("No KLAN phrases on the training corpus")
    sample = {
        "id": "sample",
        "tokens": [
            "Иван",
            "Петров",
            "приехал",
            "в",
            "Москву",
            "15",
            "мая",
            "2024",
            "года",
            ".",
        ],
    }
    for name in ("russian_entities", "russian_dates", "russian_dependencies"):
        items = nlp_batch(nlp, name, [sample])[0]
        if not items:
            raise ValueError(f"No diagnostic results from {name}")
        print(name, len(items))
    print("Upstream checks passed. Training data and tools available.")


def experiment(cfg, action, cli, nlp, out, *, paid=False, resume=None):
    """Compile the same CLI invocations for a clean checkout and a local workspace."""
    exp, route, limits, graph, tools = (
        cfg[k] for k in ("experiment", "route", "limits", "graph", "tools")
    )
    data = Path(exp["data"])
    if action in TERM_RUNS:
        target = resume if resume else out / (action + "-" + uuid4().hex[:12])
        return "languageagent.term_experiment", [
            "--settings",
            cfg["terms"]["settings"],
            "--data",
            data,
            "--klan",
            cli,
            "--out",
            target,
            *(["--pilot"] if action == "terms-pilot" else []),
            *(["--paid"] if paid else []),
            *(["--resume"] if resume else []),
        ]
    shared = [
        "--task",
        exp["task"],
        "--seed",
        exp["seed"],
        "--model",
        route["model"],
        "--provider",
        route["provider"],
        "--max-calls",
        limits["calls"],
        "--usd",
        limits["usd"],
    ]
    if paid and action not in PAID or action == "pilot" and not paid:
        raise ValueError("Explicit paid pilot required")
    kind = {"graph": "graph", "tools": "tools"}.get(action, "baseline")
    bound = ["--budget-plan", limits[kind]]
    ouro = ["--ouroboros", ROOT / "modules/ouroboros"]
    sizes = ["--train", exp["train"], "--val", exp["validation"]]
    if action == "tools":
        if exp["task"] == "re" and (
            tools["corpus"] != "ruserrc" or tools["method"] == "consensus"
        ):
            raise ValueError("RE needs RuSERRC and a single or critic extraction")
        folder = paths(data)[tools["corpus"]]
        return "languageagent.tool_study", [
            *shared,
            *bound,
            *ouro,
            "--data",
            folder,
            "--out",
            out / ("tools-" + uuid4().hex[:12]),
            "--phase",
            "train",
            "--source",
            tools["source"],
            "--menu",
            *tools["menu"],
            "--method",
            tools["method"],
            "--n",
            tools["count"],
            "--k",
            tools["examples"],
            "--pool-size",
            tools["diversity_pool"],
            "--offset",
            tools["offset"],
            *(
                ["--frozen-run", tools["frozen_run"], "--arm", tools["arm"]]
                if tools["frozen_run"]
                else []
            ),
            "--klan",
            cli,
            "--python",
            nlp,
            *(["--paid"] if paid else []),
        ]
    common = [
        *shared,
        *ouro,
        "--data",
        data,
        "--out",
        out,
        *sizes,
        "--candidates",
        *exp["candidate_scenarios"],
    ]
    if action == "graph":
        return "languageagent.graph_experiment", [
            "pilot" if paid else "preflight",
            *common,
            *bound,
            "--application",
            exp["application"],
            "--rounds",
            graph["rounds"],
            "--repeats",
            graph["repeats"],
            *(["--trace-diagnosis"] if graph["diagnose"] else []),
        ]
    mode = {"pilot": "run", "smoke": "smoke", "preflight": "preflight"}[action]
    return "languageagent", [
        mode,
        *common,
        "--pilot",
        "--test",
        exp["application"],
        "--steps",
        exp["steps"],
        *([] if mode == "smoke" else bound),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "setup",
            "diagnostics",
            "prepare",
            "check",
            "doctor",
            "smoke",
            "pilot",
            "tools",
            "graph",
            "preflight",
            "test",
            "terms-check",
            *sorted(TERM_RUNS),
        ),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/local.toml"))
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--local", action="store_true")
    a = parser.parse_args()
    if a.local and (a.action not in TERM_RUNS or a.paid):
        parser.error("Local inference requires terms or terms-pilot without -Paid")
    if a.resume and a.action not in TERM_RUNS:
        parser.error("Resume is only supported for term experiments")
    if a.paid and a.action not in PAID or (a.action == "pilot" and not a.paid):
        parser.error("Pilot billing requires explicit selection")
    cfg = settings(a.config, terms=a.action in TERM_RUNS or a.action == "terms-check")
    route, exp = cfg["route"], cfg["experiment"]
    data, out = Path(exp["data"]), Path(exp["output"])
    key = os.environ.pop(
        "ROUTERAI_API_KEY" if a.action in TERM_RUNS else route["key_env"], None
    )
    if not a.paid:
        key = None
    for k in list(os.environ):
        if k.upper().endswith("_API_KEY"):
            os.environ.pop(k)
    if a.action == "terms-check":
        command(
            "languageagent.term_experiment",
            ["--check", "--settings", cfg["terms"]["settings"]],
        )
        return
    if a.action == "check":
        command(
            "languageagent",
            ["check", "--model", route["model"], "--provider", route["provider"]],
        )
        return
    if a.action in ("setup", "prepare"):
        prepare_data(data, a.refresh)
        if a.action == "prepare":
            return
    nlp = Path(os.environ["LA_NLP"])
    cli = configure_klan(cfg["klan"])
    if a.action in ("setup", "doctor"):
        doctor(data, cli, nlp)
        if a.action == "doctor":
            return
    if a.action == "diagnostics":
        folders = paths(data)
        target = out / ("diagnostics-" + uuid4().hex[:12] + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        command(
            "languageagent.tool_diagnostics",
            [
                "--data",
                data,
                "--lab",
                folders["inscriptor"],
                "--fact",
                folders["factrueval"],
                "--klan",
                cli,
                "--python",
                nlp,
                "--out",
                target,
            ],
        )
        print("Train-only diagnostics:", target)
        return
    if a.action == "test":
        command("unittest", ["discover", "-s", "tests"])
        subprocess.run(
            [
                str(nlp),
                "-B",
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-p",
                "test_nlp_tools.py",
            ],
            check=True,
        )
        return
    if a.action == "setup":
        cfg["tools"].update(count=1, arm="", frozen_run="")
        for action in ("preflight", "graph", "smoke", "tools"):
            module, args = experiment(cfg, action, cli, nlp, out)
            print("Offline check:", action, flush=True)
            result = command(module, args, quiet=True)
            if (
                action == "preflight"
                and not json.loads(result)["forecast"]["lower_bound"][
                    "fits_call_limits"
                ]
            ):
                raise RuntimeError("Pilot call ceilings too low")
        command(
            "languageagent.rehearsal",
            [
                "--task",
                exp["task"],
                "--data",
                data,
                "--out",
                out,
                "--ouroboros",
                ROOT / "modules/ouroboros",
            ],
            quiet=True,
        )
        print(
            "Setup verified. No model API calls. Use start.ps1 terms-check to check the public routes."
        )
        return
    module, args = experiment(
        cfg, a.action, cli, nlp, out, paid=a.paid, resume=a.resume
    )
    if a.local:
        args.append("--local")
    if a.paid:
        if a.action in TERM_RUNS:
            from .term_experiment import config_plan

            study = corpus.read(Path(cfg["terms"]["settings"]))
            config_plan(study, a.action == "terms-pilot")
            print("RouterAI", a.action, study["models"], flush=True)
            print("Paired search: self and teacher", study["teacher"], flush=True)
            print(
                "This sends documents to RouterAI. Manage account safeguards on the provider side.",
                flush=True,
            )
        else:
            print(
                "Explicit paid development pilot:",
                route["model"],
                route["provider"],
                cfg["limits"]["usd"],
                "USD ceiling",
                cfg["limits"]["calls"],
                "call ceiling",
            )
        if not key:
            if not sys.stdin.isatty():
                raise RuntimeError(
                    "Set the configured API key environment variable for a non-interactive pilot"
                )
            key = getpass.getpass(
                ("RouterAI" if a.action in TERM_RUNS else "OpenRouter")
                + " API key (hidden): "
            )
        if not key or not key.strip():
            raise ValueError("Missing key")
    command(module, args, key=key)


if __name__ == "__main__":
    main()
