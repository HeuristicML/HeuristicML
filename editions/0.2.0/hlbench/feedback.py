"""Reduce accidental raw-data exposure in the bounded development shell tail.

Call on the trusted host, before recording or transporting any output. Keep
typed execution metadata separate. This is a guardrail for cooperative agents:
fragments, transformed data and small arrays can pass, and coincidences can
hide benign text. It cannot enforce isolation against a hostile program.
"""

import json
from pathlib import Path
import re
import string


_TEXT = {
    "translation": ("source.de", "reference.en"),
    "vision": ("input/captions.json",),
    "compression": ("input",),
}
# Mask just the identifying field in diagnostic paths, as in pip's
# pip._internal.utils.misc.redact_netloc. Keep the extension and the error.
_IDS = {
    "detection": re.compile(r"(?<![\da-f])[\da-f]{20}(?![\da-f])", re.I),
    "rain": re.compile(r"(?<![\da-f])[\da-f]{24}(?![\da-f])", re.I),
    "speech": re.compile(
        r"(?<!\d)\d+-\d+-\d{4}(?!\d)|(?<!\d)\d{6}(?=\.(?:wav|f32)\b)|(?<![\w.])0\d{5}(?![\w.])",
        re.I,
    ),
    "vision": re.compile(r"(?<!\d)\d{4}(?=\.png\b)", re.I),
}
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CONTROL = re.compile(r"[\x00-\x07\x0b\x0e-\x1a\x1c-\x1f\x7f]")
_BYTE = re.compile(r"\\x[0-9a-fA-F]{2}")
_ENCODED = re.compile(
    r"(?:iVBORw0KGgo|/9j/|UklGR|k05VTVBZ)[A-Za-z0-9+/]{8,}|[A-Za-z0-9+/]{100,}"
    r"|(?m:^[A-Za-z0-9+/]{72,}={0,2}\r?$)"
    r"|(?m:^(?![0-9a-fA-F]{64})[A-Za-z0-9+/]{64}\r?\n[A-Za-z0-9+/]{16,})"
    r"|(?m:^[0-9a-fA-F]{60}\r?\n[0-9a-fA-F]{16,})"
    r"|(?im:^[ \t]*[0-9a-f]{6,16}:?[ \t]+(?:[0-9a-f]{2,8}[ \t]+){4})"
)
_XML = re.compile(
    r"(?:(?<!\w)<|</)(annotation|folder|filename|source|database|image|owner|flickrid|"
    r"size|width|height|depth|segmented|object|name|pose|truncated|difficult|bndbox|"
    r"xmin|ymin|xmax|ymax|mediawiki|page|title|revision|contributor|username|id|"
    r"timestamp|minor|comment|text|ip|\?xml)(?=[ \t]*/?>|[ \t]+[\w:-]+\s*=)",
    re.I,
)
# Compression parsers compare against individual tags or their prefixes.
_TAG_LITERAL = re.compile(r"""(["'])</?\w+[ \t]*/?>?\1""")
_VECTOR = re.compile(r"(?<![\w.])(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[\s,\[\]]+){48}")
_PUNCT = (string.punctuation + " \t\r\v\f").encode()
_WORD = re.compile(rb"[a-z0-9\x80-\xff]+")
_ESCAPED = re.compile(r"\\u([0-9a-fA-F]{4})")
_FIELD = re.compile(rb"""['"\t:|=,]+""")


def _plain(line):
    # json.dumps escapes umlauts by default. Avoid executing or evaluating
    # any content, including for malformed escape sequences.
    line = _ESCAPED.sub(lambda m: chr(int(m[1], 16)), line)
    line = line.replace("\\n", "\t").replace("\\r", "\t").replace("\\t", "\t")
    return line.lower().encode(errors="replace")


def _read_split(data, split, name):
    path = data
    for part in (split, *name.split("/")):
        path = path / part
        if path.is_symlink():
            raise ValueError("Unexpected link in development data")
    if not path.is_file():
        raise ValueError("Missing development reference")
    return path.read_bytes()


def _owner_sequence(data, visible):
    # Match contiguous labels, including wrapped NumPy lists. Do not suppress
    # arbitrary short vectors (e.g. a six-recall report or a histogram).
    width = 10
    windows = set()
    for part in re.split(r"[^\d,\s\[\]]+", visible):
        seq = re.findall(r"\b\d{1,4}\b", part)
        windows.update(tuple(seq[i:i + width]) for i in range(len(seq) - width + 1))
    if windows:
        for split in ("train", "dev"):
            labels = json.loads(_read_split(data, split, "owners.json"))
            if not isinstance(labels, list) or not labels or not all(type(i) is int for i in labels):
                raise ValueError("Invalid owner indices")
            labels = list(map(str, labels))
            if any(tuple(labels[i:i + width]) in windows for i in range(len(labels) - width + 1)):
                return True
    return False


def _references(task, data, visible):
    """Only inspect the fixed files mounted in development. Never follow links."""
    rows = set()
    # head -c and the harness tail cutoff may bisect a record. Check just the
    # two boundary fragments as substrings, bounding scans of the full corpus.
    body = visible.removeprefix("[tail only]\n").strip()
    edges = {
        b"".join(_WORD.findall(_plain(line)))
        for line in (body.partition("\n")[0], body.rpartition("\n")[2])
    }
    for split in ("dev",) if task == "compression" else ("train", "dev"):
        for name in _TEXT[task]:
            raw = _read_split(data, split, name)
            if task == "vision":
                captions = json.loads(raw)
                if not isinstance(captions, list) or not all(isinstance(c, str) for c in captions):
                    raise ValueError("Invalid captions")
                raw = "\n".join(captions).lower().encode()
            # Prepared IWSLT is already lowercased. Also match ASCII capitals
            # from fixtures and enwik9 without decoding its cut UTF-8 edges.
            compact = raw.lower().translate(None, _PUNCT)
            rows.update(compact.split(b"\n"))
            rows.update(edge for edge in edges if len(edge) >= 24 and edge in compact)
    rows.discard(b"")
    return rows


def _matches(line, rows):
    # Whole rows include short utterances. Use longer spans inside other
    # diagnostics so common short phrases do not swallow compiler messages.
    plain = _plain(line)
    words = _WORD.findall(plain)
    if not words:
        return False
    flat = b"".join(words)
    if flat in rows and (len(words) > 1 or line.rstrip().endswith((".", "!", "?"))):
        return True
    for field in _FIELD.split(plain):
        field = field.strip()
        key = field.translate(None, _PUNCT)
        if (
            field.endswith((b".", b"!", b"?")) or (len(key) >= 6 and b" " in field)
        ) and key in rows:
            return True
    start = 0
    for i, word in enumerate(words):
        end = start + len(word)
        # Bound inline searches at the IWSLT cleaner's 175-token limit.
        # Whole-line and delimited field checks above have no length cap.
        for other in words[i + 1 : i + 175]:
            end += len(other)
            if end - start >= 12 and flat[start:end] in rows:
                return True
        start += len(word)
    return False


def _notice(reason):
    return f"[withheld {reason}. Use aggregates or synthetic examples.]\n"


def sanitize(task: str, data: Path, text: str) -> tuple[str, dict]:
    """Return filtered feedback and sparse reason counts without matched excerpts.

    Counts refer to masked IDs, suppressed lines or a withheld payload. The
    caller must not fall back to raw output if filtering fails.
    """
    if task not in _TEXT and task not in _IDS:
        raise ValueError("Unknown feedback task")
    if not text:
        return text, {}
    visible = _ANSI.sub("", text)
    # A raw binary tail can contain printable islands separated by newlines.
    # Discard the whole payload rather than forwarding those islands.
    if (
        _CONTROL.search(visible)
        or visible.count("\ufffd") >= 2
        or len(_BYTE.findall(visible)) >= 6
        or _ENCODED.search(visible)
    ):
        return _notice("possible binary dump"), {"binary": 1}
    if _VECTOR.search(visible):
        return _notice("long numeric array"), {"array": 1}
    # A masked image ID does not anonymize a VOC ground-truth object.
    if task == "detection" and re.search(r"""["']gold["']\s*:\s*\{""", visible):
        return _notice("development annotations"), {"annotation": 1}
    try:
        if task == "vision" and _owner_sequence(data, visible):
            return _notice("development annotations"), {"annotation": 1}
        rows = _references(task, data, visible) if task in _TEXT else None
    except (OSError, ValueError, RecursionError):
        return _notice("unavailable development text"), {"reference_unavailable": 1}

    result, counts = [], {}
    previous = closing_tag = None
    for original in text.splitlines(keepends=True):
        line = _ANSI.sub("", original)
        reason = None
        tag = (
            _XML.search(_TAG_LITERAL.sub("", line))
            if task in ("detection", "compression")
            else None
        )
        if tag or closing_tag:
            reason = "xml"
            # A pretty-printed block can include bare values on separate lines.
            stripped = line.lstrip()
            if (
                not closing_tag
                and stripped.startswith("<")
                and not stripped.startswith(("</", "<?"))
                and "/>" not in line
            ):
                closing_tag = f"</{tag[1].lower()}>"
            if closing_tag and closing_tag in line.lower():
                closing_tag = None
        elif rows and _matches(line, rows):
            reason = "dataset_text"
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
            if previous != reason:
                result.append(_notice("dataset text" if reason == "dataset_text" else "XML data"))
        else:
            if task in _IDS:
                masked, n = _IDS[task].subn("[ID]", line)
                if n:
                    counts["id"] = counts.get("id", 0) + n
                    original = masked
            result.append(original)
        previous = reason
    return "".join(result), counts
