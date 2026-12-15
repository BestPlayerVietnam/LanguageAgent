"""Read only the verifiable version marker of an archival .vc candidate."""

from pathlib import Path


MAX_VERSION_IN_SOURCE = 5


def inspect_vc(path):
    """Inspect the legacy KNManager header without interpreting the binary body."""
    file = Path(path)
    with file.open("rb") as stream:
        header = stream.read(2)
    return _inspect_header(file.name, header)


def _inspect_header(name, header):
    result = {"file": name, "header_hex": header.hex(), "version": None, "verified": False}
    if not header or header == b"#":
        result["status"] = "truncated_header"
    elif header[0] != ord("#"):
        result["status"] = "unmarked_version_0_candidate"
    else:
        version = header[1]
        result["version"] = version
        result["status"] = "recognized_marker" if version <= MAX_VERSION_IN_SOURCE else "unsupported_version"
    return result
