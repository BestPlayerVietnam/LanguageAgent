"""Machine-readable command line for KLAN's semantic dictionary."""

import argparse
from pathlib import Path
import subprocess
import sys

from . import (
    Lexicon, LexiconError, enrich_analysis, export_rdf_xml, import_klan_snapshot,
    import_rdf_xml, inspect_vc, load_json,
)
from .io import json_bytes, parse_json, write_atomic
from .klan_adapter import snapshot_paths
from .model import object_fields
from .vc_audit import audit_vc
from .vc_records import RECORD_SECTIONS, export_vc
from .dialing import DialingModel, publish_dialing
from .phrases import edit_snapshot, list_phrases


def _input(path):
    return sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()


def _json(path):
    return parse_json(_input(path))


def _output(path, data):
    if path == "-":
        sys.stdout.buffer.write(data)
    else:
        write_atomic(path, data)


def _protect(output, inputs):
    if output != "-" and Path(output).resolve() in {Path(path).resolve() for path in inputs if path != "-"}:
        raise LexiconError("output would replace an input file")


def _with_context(parser):
    parser.add_argument("--context", action="append", help="class ID, repeat for multiple contexts")
    parser.add_argument("--features", metavar="FILE", help="JSON evidence object")


def _parser():
    parser = argparse.ArgumentParser(prog="python -m lexicon", description="KLAN semantic dictionary")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="create an empty dictionary")

    validate = commands.add_parser("validate", help="validate a JSON dictionary and report inheritance conflicts")
    validate.add_argument("dictionary")

    search = commands.add_parser("search", help="find senses by spelling or text")
    search.add_argument("dictionary")
    search.add_argument("query")
    search.add_argument("--mode", choices=("exact", "prefix", "text"), default="exact")
    search.add_argument("--class", dest="class_id")
    search.add_argument("--context")
    search.add_argument("--limit", type=int, default=50)

    resolve = commands.add_parser("resolve", help="select a sense from a spelling or KLAN mention")
    resolve.add_argument("dictionary")
    mention = resolve.add_mutually_exclusive_group(required=True)
    mention.add_argument("term", nargs="?")
    mention.add_argument("--mention", metavar="FILE")
    _with_context(resolve)

    show = commands.add_parser("show", help="show a class or sense with inherited attributes")
    show.add_argument("dictionary")
    show.add_argument("entity", choices=("class", "sense"))
    show.add_argument("id")
    show.add_argument("--context")

    update = commands.add_parser("update", help="apply a JSON {upsert, remove} patch")
    update.add_argument("dictionary")
    update.add_argument("patch")

    import_json = commands.add_parser("import-json", help="validate and copy a JSON dictionary")
    import_json.add_argument("source")

    import_rdf = commands.add_parser("import-rdf", help="import RDF/XML or OWL RDF/XML")
    import_rdf.add_argument("source")
    import_rdf.add_argument("--language", default="ru", help="preferred labels in external RDF/XML")

    export = commands.add_parser("export", help="export JSON or OWL RDF/XML")
    export.add_argument("dictionary")
    export.add_argument("--format", choices=("json", "rdf", "owl"), default="json")

    native = commands.add_parser("import-klan", help="import a KLAN 2.0 vocabulary snapshot")
    native.add_argument("prefix")

    phrases = commands.add_parser("phrases", help="list phrases from a native KLAN snapshot")
    phrases.add_argument("prefix")

    edit_phrases = commands.add_parser("edit-phrases", help="publish a separate snapshot with a phrase patch")
    edit_phrases.add_argument("prefix")
    edit_phrases.add_argument("patch", help="JSON patch file or '-' for stdin")
    edit_phrases.add_argument("destination", help="new directory for the complete snapshot")
    edit_phrases.set_defaults(output="-")

    paradigm = commands.add_parser("dialing-paradigm", help="read a native Dialing paradigm and grammar tags")
    paradigm.add_argument("source")
    paradigm.add_argument("index", type=int)
    paradigm.add_argument("--stem")

    edit_model = commands.add_parser("dialing-edit", help="append paradigms or lemmas in a new Dialing directory")
    edit_model.add_argument("source")
    edit_model.add_argument("patch", help="JSON patch file or '-' for stdin")
    edit_model.add_argument("destination")
    edit_model.set_defaults(output="-")

    enrich = commands.add_parser("enrich", help="enrich JSON from klan_cli analyze")
    enrich.add_argument("dictionary")
    enrich.add_argument("analysis")
    _with_context(enrich)

    analyze = commands.add_parser("analyze", help="run klan_cli analyze locally and enrich its JSON")
    analyze.add_argument("dictionary")
    analyze.add_argument("text", help="UTF-8 text file or '-' for stdin")
    analyze.add_argument("--klan-cli", required=True)
    analyze.add_argument("--vocabulary")
    analyze.add_argument("--dialing", metavar="DIRECTORY")
    analyze.add_argument("--mode", choices=("morphological", "words", "text", "phrases", "full", "learning"),
                         default="full")
    analyze.add_argument("--timeout", type=int, default=60)
    _with_context(analyze)

    inspect = commands.add_parser("inspect-vc", help="inspect a legacy binary version marker")
    inspect.add_argument("source")

    audit = commands.add_parser("audit-vc", help="audit the physical layout of legacy KLAN .vc v4 or v5")
    audit.add_argument("source")

    archive = commands.add_parser("export-vc", help="export read-only archival records as JSON")
    archive.add_argument("source")
    archive.add_argument("-o", "--output", required=True, help="JSON destination or explicit - for stdout")
    archive.add_argument("--encoding", help="explicit source text encoding, for example cp1251 (default raw hex)")
    archive.add_argument("--section", action="append", choices=RECORD_SECTIONS,
                         help="repeat to select record sections (default all)")

    for command in (init, validate, search, resolve, show, update, import_json, import_rdf,
                    export, native, phrases, paradigm, enrich, analyze, inspect, audit):
        command.add_argument("-o", "--output", default="-", help="output file (default UTF-8 stdout)")
    return parser


def _analyze(args):
    executable = Path(args.klan_cli).resolve()
    if args.timeout < 1:
        raise LexiconError("timeout must be positive")
    command = [str(executable), "analyze", "--mode", args.mode]
    protected = [args.text, args.dictionary, args.klan_cli]
    if args.vocabulary:
        command.extend(["--vocabulary", args.vocabulary])
        protected.extend(snapshot_paths(args.vocabulary).values())
    if args.dialing:
        command.extend(["--dictionary", args.dialing])
        dialing = Path(args.dialing).resolve()
        if args.output != "-" and dialing in Path(args.output).resolve().parents:
            raise LexiconError("output would modify the Dialing data directory")
    if args.features:
        protected.append(args.features)
    _protect(args.output, protected)
    process = subprocess.run(command, input=_input(args.text), capture_output=True, timeout=args.timeout)
    if process.returncode != 0:
        details = process.stderr.decode("utf-8", errors="replace").strip()
        raise LexiconError(f"klan_cli exited with code {process.returncode}: {details}")
    return parse_json(process.stdout)


def _execute(args):
    command = args.command
    if command == "init":
        return Lexicon().to_dict()
    if command == "export-vc":
        if args.output != "-" and Path(args.output).suffix.lower() == ".vc":
            raise LexiconError("archive export output must not have a legacy .vc extension")
        _protect(args.output, [args.source])
        return export_vc(args.source, encoding=args.encoding, sections=args.section)
    if command in ("import-json", "import-rdf", "inspect-vc", "audit-vc"):
        _protect(args.output, [args.source])
        if command == "audit-vc":
            return audit_vc(args.source)
        if command == "inspect-vc":
            return inspect_vc(args.source)
        data = _input(args.source)
        result = Lexicon(parse_json(data)) if command == "import-json" else import_rdf_xml(
            data, preferred_language=args.language
        )
        return result.to_dict()
    if command == "import-klan":
        if args.output != "-" and Path(args.output).suffix.lower() == ".vc":
            raise LexiconError("import output must not have a legacy .vc extension")
        _protect(args.output, snapshot_paths(args.prefix).values())
        return import_klan_snapshot(args.prefix).to_dict()

    if command == "phrases":
        _protect(args.output, snapshot_paths(args.prefix).values())
        return list_phrases(args.prefix)
    if command == "edit-phrases":
        return edit_snapshot(args.prefix, _json(args.patch), args.destination)
    if command == "dialing-paradigm":
        source = Path(args.source)
        _protect(args.output, [source / "rmorphs.mrd", source / "rgramtab.tab"])
        return DialingModel(source).inspect(args.index, args.stem)
    if command == "dialing-edit":
        return publish_dialing(args.source, _json(args.patch), args.destination)
    lexicon = load_json(args.dictionary)
    if command != "update":
        _protect(args.output, [args.dictionary])
    if command == "validate":
        document = lexicon.to_dict()
        conflicts = []
        for collection in ("classes", "senses"):
            entity = "class" if collection == "classes" else "sense"
            for row in document[collection]:
                inherited = lexicon.effective_attributes(row["id"], entity=entity)["conflicts"]
                if inherited:
                    conflicts.append({"id": row["id"], "entity": entity, "attributes": inherited})
        return {"valid": True, "schema": document["schema"], "conflicts": conflicts}
    if command == "search":
        return lexicon.search(args.query, mode=args.mode, class_id=args.class_id,
                              context=args.context, limit=args.limit)
    if command == "resolve":
        inputs = [path for path in (args.mention, args.features) if path is not None]
        _protect(args.output, inputs)
        if inputs.count("-") > 1:
            raise LexiconError("stdin can supply one input")
        mention = _json(args.mention) if args.mention else args.term
        return lexicon.resolve(mention, contexts=args.context or (),
                               features=_json(args.features) if args.features else None)
    if command == "show":
        if args.entity == "class":
            if args.context is not None:
                raise LexiconError("--context applies to sense relations")
            return lexicon.class_info(args.id)
        return lexicon.sense(args.id, context=args.context)
    if command == "update":
        _protect(args.output, [args.patch])
        change = _json(args.patch)
        object_fields(change, (), ("upsert", "remove"), "patch")
        return lexicon.with_changes(**change).to_dict()
    if command == "export":
        return lexicon.to_dict() if args.format == "json" else export_rdf_xml(lexicon)
    primary = args.analysis if command == "enrich" else args.text
    if primary == "-" and args.features == "-":
        raise LexiconError("stdin can supply one input")
    _protect(args.output, [path for path in (primary, args.features) if path is not None])
    analysis = _json(primary) if command == "enrich" else _analyze(args)
    return enrich_analysis(lexicon, analysis, contexts=args.context,
                           features=_json(args.features) if args.features else None)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _execute(args)
        _output(args.output, result if isinstance(result, bytes) else json_bytes(result))
    except (LexiconError, OSError, UnicodeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
