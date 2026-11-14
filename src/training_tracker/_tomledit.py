"""Change one value in a TOML file without disturbing the rest. Standard library only.

Python reads TOML but does not write it, and a settings file is something
people annotate by hand: writing it back from parsed data would delete their
comments and reorder their keys. So an edit here touches only the lines of one
key and leaves every other line as it was.

Every edit is checked before anything is written. The new text must parse, the
key must hold the new value, and every other value must be exactly what it was.
If that does not hold, nothing is written and the caller is told to edit the
file by hand. A cautious refusal is better than a settings file that silently
means something else.
"""

from __future__ import annotations

import json
import math
import re
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._util import atomic_write_text

_BARE = re.compile(r"[A-Za-z0-9_-]+")
_PART = r"""(?:[A-Za-z0-9_-]+|"(?:[^"\\]|\\.)*"|'[^']*')"""
_DOTTED = rf"{_PART}(?:\s*\.\s*{_PART})*"
_PAIR = re.compile(rf"^\s*({_DOTTED})\s*=")
_HEADER = re.compile(rf"^\s*\[\s*({_DOTTED})\s*\]\s*(?:#.*)?$")
_ONE_PART = re.compile(r"""\s*(?:([A-Za-z0-9_-]+)|"((?:[^"\\]|\\.)*)"|'([^']*)')\s*""")

_MISSING = object()
_ESCAPES = {"\\": "\\\\", '"': '\\"', "\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f"}
_ESCAPES["\r"] = "\\r"

Key = tuple[str, ...]


# --- writing values -------------------------------------------------------------


def _is_control(char: str) -> bool:
    return ord(char) < 32 or ord(char) == 127


def _format_string(text: str) -> str:
    # A Windows path reads better as a literal string, which has no escapes.
    if "\\" in text and "'" not in text and not any(_is_control(char) for char in text):
        return f"'{text}'"
    out = []
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif _is_control(char):
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def format_key(parts: Iterable[str]) -> str:
    """A key, dotted if it has several parts, quoting the parts that need it."""
    return ".".join(part if _BARE.fullmatch(part) else _format_string(part) for part in parts)


def format_value(value: Any) -> str:
    """TOML text for a string, boolean, number, list of strings or flat table of strings."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("only finite numbers can be written")
        return repr(value)
    if isinstance(value, str):
        return _format_string(value)
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return "[" + ", ".join(_format_string(item) for item in value) + "]"
    if isinstance(value, dict) and all(
        isinstance(name, str) and isinstance(item, str) for name, item in value.items()
    ):
        if not value:
            return "{}"
        inner = ", ".join(
            f"{format_key((name,))} = {_format_string(item)}" for name, item in value.items()
        )
        return "{ " + inner + " }"
    raise ValueError(f"cannot write a value of type {type(value).__name__}")


# --- reading the layout of a file -----------------------------------------------


@dataclass
class _Line:
    text: str
    start: bool  # False for the later lines of a value that spans several lines
    kind: str  # "blank", "comment", "header", "pair", "other" or "continuation"
    key: Key | None = None  # of a header or a pair, when it could be read
    comment_at: int | None = None


def _key_parts(text: str) -> Key | None:
    parts = []
    position = 0
    while True:
        match = _ONE_PART.match(text, position)
        if not match:
            return None
        bare, basic, literal = match.groups()
        if bare is not None:
            parts.append(bare)
        elif basic is not None:
            try:
                parts.append(json.loads(f'"{basic}"'))
            except ValueError:
                return None
        else:
            parts.append(literal)
        position = match.end()
        if position >= len(text):
            return tuple(parts)
        if text[position] != ".":
            return None
        position += 1


def _advance(text: str, depth: int, multiline: str, begin: int) -> tuple[int, str, int | None]:
    """Follow brackets and strings along one line.

    Returns the bracket depth and the open multi-line string delimiter at the
    end of the line, and where a comment starts on it, if one does.
    """
    index = begin
    quote = ""
    while index < len(text):
        char = text[index]
        if multiline:
            if multiline == '"""' and char == "\\":
                index += 2
            elif text.startswith(multiline, index):
                index += 3
                while index < len(text) and text[index] == multiline[0]:
                    index += 1  # up to two quotes may sit just inside the closing delimiter
                multiline = ""
            else:
                index += 1
            continue
        if quote:
            if quote == '"' and char == "\\":
                index += 2
                continue
            if char == quote:
                quote = ""
            index += 1
            continue
        if char == "#":
            return depth, multiline, index
        if text.startswith(('"""', "'''"), index):
            multiline = text[index : index + 3]
            index += 3
            continue
        if char in "\"'":
            quote = char
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth = max(0, depth - 1)
        index += 1
    return depth, multiline, None


def _scan(lines: list[str]) -> list[_Line]:
    out = []
    depth = 0
    multiline = ""
    for text in lines:
        start = depth == 0 and not multiline
        line = _Line(text, start, "continuation")
        begin = 0
        if start:
            stripped = text.strip()
            if not stripped or stripped.startswith("#"):
                line.kind = "comment" if stripped else "blank"
                out.append(line)
                continue
            if stripped.startswith("["):
                # A table header, or an array of tables, which this module
                # never edits: its key stays unread, so nothing matches it.
                header = _HEADER.match(text)
                line.kind = "header"
                line.key = _key_parts(header.group(1)) if header else None
                out.append(line)
                continue
            pair = _PAIR.match(text)
            line.kind = "pair" if pair else "other"
            if pair:
                line.key = _key_parts(pair.group(1))
                begin = pair.end()
        depth, multiline, line.comment_at = _advance(text, depth, multiline, begin)
        out.append(line)
    return out


def _find_pair(doc: list[_Line], parts: Key) -> tuple[int, int] | None:
    """The lines `[first, end)` that assign `parts`, wherever its table is written."""
    table: Key | None = ()
    for index, line in enumerate(doc):
        if line.kind == "header":
            table = line.key
        elif line.kind == "pair" and table is not None and line.key is not None:
            # `[a]` then `b.c = 1` and `[a.b]` then `c = 1` both assign a.b.c.
            if table + line.key == parts:
                end = index + 1
                while end < len(doc) and not doc[end].start:
                    end += 1
                return index, end
    return None


def _insert_position(doc: list[_Line], table: Key) -> tuple[int, bool, bool] | None:
    """Where a new key of `table` goes, and whether a blank line belongs before or after it.

    None when the file has no header for that table.
    """
    begin = 0
    if table:
        headers = [i for i, line in enumerate(doc) if line.kind == "header" and line.key == table]
        if not headers:
            return None
        begin = headers[0] + 1
    end = next((i for i in range(begin, len(doc)) if doc[i].kind == "header"), len(doc))
    values = [i for i in range(begin, end) if doc[i].kind not in ("blank", "comment")]
    if values:
        return values[-1] + 1, False, False
    if not table:
        # No top-level value yet: straight after the comment that opens the
        # file, kept apart from that comment and from whatever follows.
        index = 0
        while index < end and doc[index].kind == "comment":
            index += 1
        return index, index > 0, index < len(doc) and doc[index].kind != "blank"
    written = [i for i in range(begin, end) if doc[i].kind != "blank"]
    return (written[-1] + 1 if written else begin), False, False


# --- checking an edit -------------------------------------------------------------


def _parts(key: str | Sequence[str]) -> Key:
    parts = tuple(key.split(".")) if isinstance(key, str) else tuple(key)
    if not parts or any(not isinstance(part, str) or not part for part in parts):
        raise ValueError(f"not a usable key: {key!r}")
    return parts


def _dig(data: Any, parts: Key) -> Any:
    for part in parts:
        if not isinstance(data, dict) or part not in data:
            return _MISSING
        data = data[part]
    return data


def _without(data: dict[str, Any], parts: Key) -> dict[str, Any]:
    """A copy of `data` with one key removed, and with the empty tables that leaves behind."""

    def copy(node: Any, depth: int) -> Any:
        if not isinstance(node, dict):
            return node
        out = {}
        for name, item in node.items():
            on_path = depth < len(parts) and name == parts[depth]
            if on_path and depth == len(parts) - 1:
                continue
            item = copy(item, depth + 1) if on_path else item
            if on_path and item == {}:
                continue
            out[name] = item
        return out

    return copy(data, 0)


def _read(path: Path) -> str:
    try:
        # utf-8-sig: editors on Windows often write a byte-order mark, which
        # the TOML parser rejects. It is not written back.
        text = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return ""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _parse(text: str, name: str) -> dict[str, Any]:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{name} is not valid TOML ({exc}); correct it by hand first") from exc


def _split(text: str) -> list[str]:
    lines = text.split("\n") if text else []
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _checked(lines: list[str], before: dict[str, Any], parts: Key, value: Any) -> str | None:
    """The file's new text if it means exactly the intended change, else None."""
    text = "\n".join(lines) + "\n" if lines else ""
    try:
        after = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    found = _dig(after, parts)
    if value is _MISSING:
        if found is not _MISSING:
            return None
    elif found is _MISSING or found != value or type(found) is not type(value):
        return None
    if _without(after, parts) != _without(before, parts):
        return None
    return text


# --- the two edits ----------------------------------------------------------------


def _candidates(lines: list[str], doc: list[_Line], parts: Key, rendered: str) -> Iterable[list]:
    """Ways of writing the change, most natural first."""
    hit = _find_pair(doc, parts)
    if hit:
        first, end = hit
        line = doc[first]
        indent = line.text[: len(line.text) - len(line.text.lstrip())]
        written_key = _PAIR.match(line.text).group(1)
        comment = ""
        if end == first + 1 and line.comment_at is not None:
            comment = "  " + line.text[line.comment_at :].rstrip()
        yield [*lines[:first], f"{indent}{written_key} = {rendered}{comment}", *lines[end:]]
        return
    # Under the key's own table, then as a dotted key under each table above it.
    for depth in range(len(parts) - 1, -1, -1):
        table, rest = parts[:depth], parts[depth:]
        new_line = f"{format_key(rest)} = {rendered}"
        where = _insert_position(doc, table)
        if where is not None:
            position, before, after = where
            added = [*([""] if before else []), new_line, *([""] if after else [])]
            yield [*lines[:position], *added, *lines[position:]]
        elif depth == len(parts) - 1:
            body = list(lines)
            while body and not body[-1].strip():
                body.pop()
            yield [*body, *([""] if body else []), f"[{format_key(table)}]", new_line]


def set_value(path: Path, key: str | Sequence[str], value: Any) -> None:
    """Set one key in a TOML file, creating the file or the key's table if needed.

    `key` is dotted (`capture.telemetry`), or a sequence of parts when a part
    itself contains a dot. Raises ValueError, and writes nothing, if the file
    is not valid TOML or the change cannot be made safely.
    """
    path = Path(path)
    parts = _parts(key)
    rendered = format_value(value)
    text = _read(path)
    before = _parse(text, path.name)
    lines = _split(text)
    for candidate in _candidates(lines, _scan(lines), parts, rendered):
        checked = _checked(candidate, before, parts, value)
        if checked is not None:
            atomic_write_text(path, checked)
            return
    raise ValueError(
        f"could not set '{'.'.join(parts)}' in {path.name} without changing something else; "
        "edit the file by hand"
    )


def unset_value(path: Path, key: str | Sequence[str]) -> bool:
    """Remove one key from a TOML file. False if the file or the key is not there."""
    path = Path(path)
    parts = _parts(key)
    if not path.is_file():
        return False
    text = _read(path)
    before = _parse(text, path.name)
    if _dig(before, parts) is _MISSING:
        return False
    lines = _split(text)
    hit = _find_pair(_scan(lines), parts)
    checked = None
    if hit:
        checked = _checked([*lines[: hit[0]], *lines[hit[1] :]], before, parts, _MISSING)
    if checked is None:
        raise ValueError(
            f"'{'.'.join(parts)}' is written in {path.name} in a form that cannot be removed "
            "safely here (a whole table, perhaps); edit the file by hand"
        )
    atomic_write_text(path, checked)
    return True
