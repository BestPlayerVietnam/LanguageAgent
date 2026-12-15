"""Portable semantic dictionary for KLAN and language agents."""

from .io import load_json
from .klan_adapter import enrich_analysis, import_klan_snapshot, theme_class_id
from .legacy import inspect_vc
from .model import Lexicon, LexiconError, SCHEMA
from .rdf import export_rdf_xml, import_rdf_xml

__all__ = (
    "Lexicon", "LexiconError", "SCHEMA", "load_json", "import_klan_snapshot", "theme_class_id",
    "enrich_analysis", "export_rdf_xml", "import_rdf_xml", "inspect_vc",
)
