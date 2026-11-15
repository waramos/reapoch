"""Scan everything git would commit, and the commits about to be pushed, for secrets.

Portable across Windows / Linux / macOS (no Unix-only shell tools), so the same
command works locally, in the pre-push hook, and in CI.

Scope
-----
Working tree (the default): every tracked file, every staged file and every
untracked file that is not ignored, which is everything `git add -A` followed
by `git commit` would record. Staged content that differs from the file on
disk, or whose file is gone from disk, is scanned as well, because `git commit`
records the staged version. Ignored files (`.pixi/`, `node_modules/`) are not
scanned: git will not commit them.

History (`--history`, `--pre-push`): every file version introduced by the
selected commits. A push publishes history, not the latest tree, so a secret
that was committed and then deleted in a later commit is still found.

The scan fails closed. If git or detect-secrets cannot be run, if git lists no
files, or if a file cannot be read or is too large to read, the exit status is
non-zero: a scan that did not happen must never look like a clean one.

Layers
------
1. Patterns (`SECRET_PATTERNS`): high-signal token shapes, applied to the
   working tree, to staged content and to history.
2. File names (`FORBIDDEN_NAMES`): environment files, machine-local
   configuration and private keys must not be committed whatever they contain.
   .gitignore keeps them out of `git add`; this also catches `git add -f`.
3. detect-secrets: entropy and keyword detectors, applied to the working tree
   and compared with the committed baseline by (filename, hashed_secret). We
   deliberately do NOT use `detect-secrets-hook`: it rewrites the baseline's
   timestamp on every run, which immediately re-marks the baseline as modified
   and makes it exit non-zero for housekeeping reasons that are
   indistinguishable from a real finding. This layer does not read history.
4. An optional local deny-list (`.secrets.local`, never committed): one string
   per line that must not appear anywhere, for the things no generic pattern
   can know, such as a user name, a host name or a home directory.

Usage:
    python scripts/scan_secrets.py                  # working tree
    python scripts/scan_secrets.py --update         # regenerate the baseline
    python scripts/scan_secrets.py --history        # all commits on local branches and tags
    python scripts/scan_secrets.py --history A..B   # the commits in a range
    python scripts/scan_secrets.py --pre-push NAME  # working tree, plus the commits a push to
                                                    # remote NAME publishes; reads the lines git
                                                    # gives a pre-push hook on standard input
"""

import argparse
import codecs
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

BASELINE = ".secrets.baseline"
DENYLIST = ".secrets.local"

# A larger file is reported instead of scanned. Nothing that big belongs in this
# repository, and reading it whole would stall the hook.
MAX_SCAN_BYTES = 10 * 1024 * 1024

# detect-secrets misses provider-prefixed tokens in bare `KEY=value` files: its
# keyword plugin expects quoted values, and its hex-entropy plugin skips tokens
# whose prefix makes them non-hex. These high-signal patterns close that gap.
# Each one is exercised by a canary in the tests.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("pk-prefixed-key", re.compile(r"\bpk_[A-Za-z0-9]{32,}")),
    ("stripe-secret-key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}")),
    ("github-fine-grained-pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{60,}")),
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("openai-api-key", re.compile(r"\bsk-[A-Za-z0-9]{32,}")),
    ("private-key-block", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    (
        "secret-assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|credential)\b"
            r"\s*[=:]\s*['\"]?([A-Za-z0-9_\-]{24,})"
        ),
    ),
]

# Values that look secret-shaped but are obviously placeholders.
PLACEHOLDER = re.compile(
    r"(?i)^(?:x{3,}|y{3,}|\.{3,}|<.*>|\$\{.*\}|your[_-]?\w*|example|changeme|"
    r"placeholder|redacted|dummy|fake|test|none|null)$"
)

ALLOWLIST_MARKER = "pragma: allowlist secret"

# File names (matched without regard to case) that must never be committed.
FORBIDDEN_NAMES = (
    # Environment files.
    ".env",
    ".env.*",
    ".envrc",
    # Machine-local configuration, and the copies editors leave beside it.
    "*.local.toml",
    "*.local.toml.*",
    "*.local.toml~",
    DENYLIST,
    # Private keys and key stores.
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "*.ppk",
    # Files in which tools keep registry and host credentials.
    ".npmrc",
    ".pypirc",
    ".netrc",
    "_netrc",
    ".git-credentials",
)

# Run stores record the host name, user name and working directory of every run.
FORBIDDEN_DIRS = (".tt", ".tt-home")

FORBIDDEN_RULE = "forbidden-file"
DENYLIST_RULE = "local-deny-list"
UNREADABLE_RULE = "unreadable-file"
TOO_LARGE_RULE = "too-large-to-scan"

OBJECT_ID = re.compile(r"[0-9a-f]{40,64}")
REMOTE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

_WIDE_BOMS = (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
# UTF-32 first: its little-endian mark begins with the UTF-16 one.
_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
    (codecs.BOM_UTF8, "utf-8-sig"),
)

# (name, line number, rule). Line 0 means the finding is about the whole file.
Hit = tuple[str, int, str]


class ScanError(Exception):
    """The scan could not be completed. Every caller must treat this as a failure."""


# --- git ---------------------------------------------------------------------


def git(*args: str, cwd: Path | None = None) -> bytes:
    """Run git and return its output. A failure is an error, never an empty result."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, check=False
        )
    except OSError as error:
        raise ScanError(f"cannot run git ({error})") from error
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ScanError(f"`git {args[0]}` failed: {detail or 'no error message'}")
    return result.stdout


def git_succeeds(*args: str, cwd: Path | None = None) -> bool:
    """Run a git command that answers a yes/no question with its exit status."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, check=False
        )
    except OSError as error:
        raise ScanError(f"cannot run git ({error})") from error
    return result.returncode == 0


def decode_name(raw: bytes) -> str:
    """Decode a path exactly as git printed it with -z (no quoting, no escaping)."""
    try:
        return os.fsdecode(raw)
    except UnicodeDecodeError as error:
        raise ScanError(f"git listed a file name that cannot be decoded: {raw!r}") from error


def repo_root(start: Path | None = None) -> Path:
    """The top of the working tree, so a run from a subdirectory still scans everything."""
    return Path(decode_name(git("rev-parse", "--show-toplevel", cwd=start).rstrip(b"\r\n")))


def candidate_files(root: Path | None = None) -> list[str]:
    """Every file git would commit: tracked, staged, and untracked but not ignored.

    Paths are relative to the top of the working tree and use forward slashes.
    `-z` makes git print names byte for byte; without it a non-ASCII name comes
    back quoted and escaped, matches no file on disk and goes unscanned.
    """
    root = root or repo_root()
    listing = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", cwd=root)
    return sorted({decode_name(raw) for raw in listing.split(b"\0") if raw})


def staged_blobs(root: Path, missing: Iterable[str] = ()) -> list[tuple[str, str]]:
    """(object id, path) of staged content that reading the working tree does not cover.

    That is content which differs from the file on disk, and the `missing`
    files, which are in the index but not on disk. `git commit` records the
    staged version, so a secret that was staged and then edited out of the
    working file, or deleted, would otherwise be committed unseen.
    """
    changed = git("diff-files", "--name-only", "-z", cwd=root).split(b"\0")
    wanted = {decode_name(raw) for raw in changed if raw} | set(missing)
    if not wanted:
        return []
    blobs = []
    for entry in git("ls-files", "--stage", "-z", cwd=root).split(b"\0"):
        meta, _, raw = entry.partition(b"\t")
        fields = meta.split()
        # Mode 160000 is a nested repository: git records a commit id, not content.
        if len(fields) == 3 and fields[0] != b"160000" and decode_name(raw) in wanted:
            blobs.append((fields[1].decode("ascii"), decode_name(raw)))
    return blobs


def history_objects(revisions: Sequence[str], root: Path) -> list[tuple[str, str]]:
    """(object id, path) of every tree and file version the selected commits introduce."""
    objects = []
    for line in git("rev-list", "--objects", *revisions, cwd=root).split(b"\n"):
        if not line:
            continue
        raw_id, has_path, raw_path = line.partition(b" ")
        object_id = raw_id.decode("ascii", errors="replace")
        if not OBJECT_ID.fullmatch(object_id):
            raise ScanError("cannot parse the object list from `git rev-list`")
        if has_path:  # A line without a path is a commit.
            objects.append((object_id, decode_name(raw_path)))
    return objects


def read_blobs(
    objects: Sequence[tuple[str, str]], root: Path
) -> Iterator[tuple[str, str, bytes | None]]:
    """Yield (object id, path, content) for each file version among `objects`.

    Content is None when the file is over MAX_SCAN_BYTES. Trees and tags are
    read and dropped. An object git cannot produce is an error, never a skip.
    """
    if not objects:
        return
    with tempfile.TemporaryFile() as request:
        request.write("".join(f"{object_id}\n" for object_id, _ in objects).encode("ascii"))
        request.seek(0)
        try:
            process = subprocess.Popen(
                ["git", "cat-file", "--batch"], cwd=root, stdin=request, stdout=subprocess.PIPE
            )
        except OSError as error:
            raise ScanError(f"cannot run git ({error})") from error
        with process:
            for object_id, path in objects:
                header = process.stdout.readline().split()
                if len(header) != 3:
                    process.kill()
                    raise ScanError(f"git could not read object {object_id} ({path})")
                kind, size = header[1], int(header[2])
                keep = kind == b"blob" and size <= MAX_SCAN_BYTES
                content = b""
                remaining = size + 1  # git writes a newline after every object
                while remaining:
                    chunk = process.stdout.read(min(remaining, 1 << 20))
                    if not chunk:
                        process.kill()
                        raise ScanError(f"git stopped while reading object {object_id} ({path})")
                    remaining -= len(chunk)
                    if keep:
                        content += chunk
                if kind == b"blob":
                    yield object_id, path, content[:size] if keep else None
        if process.returncode != 0:
            raise ScanError("`git cat-file` failed")


# --- pattern, file-name and deny-list layers ---------------------------------


def decode_text(raw: bytes) -> str:
    """Decode file content for scanning. Never raises and never drops a file.

    UTF-16 is common on Windows (PowerShell redirection writes it). Read as
    UTF-8 it has a NUL between every character, so no pattern can match and the
    file would pass unscanned.
    """
    for mark, encoding in _BOMS:
        if raw.startswith(mark):
            return raw.decode(encoding, errors="replace")
    if b"\x00" in raw:
        # UTF-16 or UTF-32 without a byte-order mark, or a binary file. Without
        # the NUL bytes any ASCII text in it, and so any token, is contiguous.
        raw = raw.replace(b"\x00", b"")
    return raw.decode("utf-8", errors="replace")


def scan_text(name: str, text: str, denylist: Sequence[str] = ()) -> list[Hit]:
    """Apply the patterns, and the local deny-list, to one file's text.

    Lines carrying the standard `pragma: allowlist secret` marker are skipped by
    the patterns, as are obvious placeholders. The marker does not excuse a
    deny-list match: a personal identifier is never an accepted false positive.
    """
    hits: list[Hit] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if denylist:
            folded = line.casefold()
            if any(entry in folded for entry in denylist):
                hits.append((name, lineno, DENYLIST_RULE))
        if ALLOWLIST_MARKER in line:
            continue
        for rule, pattern in SECRET_PATTERNS:
            match = pattern.search(line)
            if not match:
                continue
            # For rules with a capture group, ignore placeholder values.
            captured = match.group(match.lastindex) if match.lastindex else None
            if captured and PLACEHOLDER.match(captured):
                continue
            hits.append((name, lineno, rule))
            break
    return hits


def pattern_findings(
    files: Iterable[str], root: Path | None = None, denylist: Sequence[str] = ()
) -> list[Hit]:
    """Scan working-tree files for the patterns detect-secrets does not catch.

    Returns (filename, line_number, rule_name). A file that cannot be read, or
    is too large to read, is reported as a finding instead of being skipped.
    """
    base = Path(root) if root is not None else Path()
    hits: list[Hit] = []
    for name in files:
        path = base / name
        try:
            if path.is_symlink():
                # git commits the text of the link, not the file it points to.
                raw = os.fsencode(os.readlink(path))
            elif path.is_dir():
                continue  # A nested repository; see nested_repositories().
            elif path.stat().st_size > MAX_SCAN_BYTES:
                hits.append((name, 0, TOO_LARGE_RULE))
                continue
            else:
                raw = path.read_bytes()
        except OSError:
            hits.append((name, 0, UNREADABLE_RULE))
            continue
        hits.extend(scan_text(name, decode_text(raw), denylist))
    return hits


def path_findings(files: Iterable[str], denylist: Sequence[str] = ()) -> list[Hit]:
    """Flag files that must not be committed at all, judged by their names."""
    hits: list[Hit] = []
    for name in files:
        parts = name.replace("\\", "/").lower().split("/")
        if any(part in FORBIDDEN_DIRS for part in parts[:-1]) or any(
            fnmatch.fnmatchcase(parts[-1], pattern) for pattern in FORBIDDEN_NAMES
        ):
            hits.append((name, 0, FORBIDDEN_RULE))
        elif denylist and any(entry in name.casefold() for entry in denylist):
            hits.append((name, 0, DENYLIST_RULE))
    return hits


def nested_repositories(files: Iterable[str], root: Path) -> list[str]:
    """Listed paths that are directories: git records a commit id for them, not content."""
    return [name for name in files if (root / name).is_dir() and not (root / name).is_symlink()]


def load_denylist(root: Path) -> list[str]:
    """Read the optional local deny-list: one forbidden string per line, `#` for comments.

    The file is ignored by git and is itself a forbidden file name. Matching
    ignores case, and a match is reported by position only, never echoed.
    """
    path = root / DENYLIST
    if not path.is_file():
        return []
    try:
        lines = decode_text(path.read_bytes()).splitlines()
    except OSError as error:
        raise ScanError(f"cannot read {DENYLIST} ({error})") from error
    entries = []
    for lineno, line in enumerate(lines, start=1):
        entry = line.strip().casefold()
        if not entry or entry.startswith("#"):
            continue
        if len(entry) < 3:
            raise ScanError(f"{DENYLIST} line {lineno} is too short to match safely (minimum 3)")
        entries.append(entry)
    return entries


# --- detect-secrets layer ----------------------------------------------------


def _batches(files: Sequence[str], limit: int = 20000) -> Iterator[list[str]]:
    """Split a file list so each command line stays under the Windows length limit."""
    batch: list[str] = []
    length = 0
    for name in files:
        if batch and length + len(name) + 3 > limit:
            yield batch
            batch, length = [], 0
        batch.append(name)
        length += len(name) + 3
    if batch:
        yield batch


def scan(files: Sequence[str], root: Path | None = None) -> dict:
    """Run detect-secrets on `files` (relative to `root`) and return one portable report.

    detect-secrets writes native path separators and a timestamp. Both are
    removed here, so a report is the same whichever machine produced it.
    """
    report: dict = {"results": {}}
    for batch in _batches(files):
        # A leading "./" stops a file name that starts with "-" being read as an option.
        arguments = [name if not name.startswith("-") else f"./{name}" for name in batch]
        try:
            result = subprocess.run(
                ["detect-secrets", "scan", *arguments],
                cwd=root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
            )
        except OSError as error:
            raise ScanError(f"cannot run detect-secrets ({error})") from error
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise ScanError(f"detect-secrets failed: {detail or 'no error message'}")
        try:
            part = json.loads(result.stdout.decode("utf-8"))
        except ValueError as error:
            raise ScanError("detect-secrets did not print a report") from error
        for key, value in part.items():
            if key == "results":
                for filename, secrets in value.items():
                    name = filename.replace("\\", "/").removeprefix("./")
                    for secret in secrets:
                        secret["filename"] = name
                    report["results"].setdefault(name, []).extend(secrets)
            elif key != "generated_at":
                report.setdefault(key, value)
    return report


def entropy_report(files: Iterable[str], root: Path) -> dict:
    """Run detect-secrets over working-tree files.

    Files are scanned where they are, except UTF-16 and UTF-32 ones:
    detect-secrets cannot read those and skips them without a word, so they are
    scanned from a UTF-8 copy in a temporary directory.
    """
    in_place: list[str] = []
    transcoded: dict[str, str] = {}
    for name in files:
        # The baseline stores hashes of accepted findings, which themselves look
        # like high-entropy secrets. This layer would flag its own records and
        # churn on every run, so the baseline is excluded from it. The pattern
        # layer still reads the baseline like any other file.
        if name == BASELINE:
            continue
        path = root / name
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SCAN_BYTES:
                continue  # Handled, or reported, by pattern_findings().
            with path.open("rb") as handle:
                wide = handle.read(4).startswith(_WIDE_BOMS)
            if wide:
                transcoded[name] = decode_text(path.read_bytes())
            else:
                in_place.append(name)
        except OSError:
            continue  # Reported as unreadable by pattern_findings().
    report = scan(in_place, root)
    if transcoded:
        with tempfile.TemporaryDirectory() as made:
            # The directory under its real name. On Windows the temporary
            # directory is often given by a short name (`C:\Users\LONGNA~1\...`);
            # detect-secrets compares a file's real path with the directory it
            # was started in, takes a file below a short name for one outside
            # it, and skips it without a word.
            copy = os.path.realpath(made)
            for name, text in transcoded.items():
                target = Path(copy) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8", errors="replace")
            for key, value in scan(list(transcoded), Path(copy)).items():
                if key == "results":
                    for name, secrets in value.items():
                        report["results"].setdefault(name, []).extend(secrets)
                else:
                    report.setdefault(key, value)
    return report


def findings(report: dict) -> set[tuple[str, str]]:
    """Reduce a report to a comparable set of (filename, hashed_secret).

    Paths are compared with forward slashes, so a baseline written on Windows
    matches a scan on Linux and the other way round.
    """
    found = set()
    for filename, secrets in report.get("results", {}).items():
        for secret in secrets:
            found.add((filename.replace("\\", "/"), secret["hashed_secret"]))
    return found


# --- commands ----------------------------------------------------------------


def _listed_files(root: Path) -> list[str]:
    files = candidate_files(root)
    if not files:
        raise ScanError(
            "git listed no files, so there was nothing to scan. Run this from inside the "
            "repository; a repository that holds this script always has files to scan."
        )
    return files


def update_baseline(root: Path) -> int:
    files = _listed_files(root)
    report = entropy_report(files, root)
    # Sorted keys, forward slashes, LF endings and no timestamp: the file is
    # byte-for-byte the same whichever machine writes it.
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    (root / BASELINE).write_bytes(text.encode("utf-8"))
    accepted = sorted(findings(report))
    print(f"Wrote {BASELINE} from {len(files)} files ({len(accepted)} accepted finding(s)).")
    for filename, digest in accepted:
        print(f"  {filename}  (sha1 {digest[:12]}...)")
    print(f"Review every accepted finding, then: git add {BASELINE}")
    return 0


def _report(
    hits: Sequence[Hit],
    entropy: Iterable[tuple[str, str]],
    where: str,
    history: bool = False,
) -> int:
    """Print the findings and what to do about them. Never prints a matched value."""
    hits = sorted(set(hits))
    entropy = sorted(entropy)
    if not hits and not entropy:
        return 0

    print(f"\nBLOCKED: {len(hits) + len(entropy)} potential secret(s) in {where}:")
    for name, lineno, rule in hits:
        print(f"  {name}:{lineno}  [{rule}]" if lineno else f"  {name}  [{rule}]")
    for filename, digest in entropy:
        print(f"  {filename}  [entropy] (sha1 {digest[:12]}...)")
    if history:
        print(
            "\n  - These file versions are part of the commits, so they are published even\n"
            "    if a later commit deleted them. Rewrite the commits before pushing; a new\n"
            "    commit on top does not remove anything.\n"
            "  - If a value is a real secret and was ever pushed anywhere, revoke it.\n"
            "  - A false positive needs `# pragma: allowlist secret` on its line in the\n"
            "    commit that introduced it.\n"
            "  - Names read `path@object`. To find the commit that introduced one:\n"
            "    git log --all --oneline --find-object=<object>"
        )
    else:
        print(
            "\n  - If it IS a secret: remove it, keep the value in an ignored file, and re-scan.\n"
            "    If it was already committed, deleting it in a new commit is not enough:\n"
            "    rewrite the commit before pushing, and revoke the secret if it was pushed.\n"
            "  - If it is a false positive: append `# pragma: allowlist secret` to the\n"
            "    line, or run `python scripts/scan_secrets.py --update` then\n"
            f"    `git add {BASELINE}` for entropy findings."
        )
    rules = {rule for _, _, rule in hits}
    if FORBIDDEN_RULE in rules:
        print(
            f"  - [{FORBIDDEN_RULE}]: the file's name marks it as machine-local or as holding\n"
            "    credentials. It must not be committed, whatever it contains."
        )
    if DENYLIST_RULE in rules:
        print(f"  - [{DENYLIST_RULE}]: the line or name contains a string listed in {DENYLIST}.")
    if rules & {UNREADABLE_RULE, TOO_LARGE_RULE}:
        print(
            f"  - [{UNREADABLE_RULE}] / [{TOO_LARGE_RULE}]: the file was NOT scanned, so it\n"
            "    cannot be called clean. Remove it or add it to .gitignore."
        )
    return 1


def check(root: Path) -> int:
    """Scan everything git would commit from the working tree."""
    files = _listed_files(root)
    baseline_path = root / BASELINE
    if not baseline_path.is_file():
        print(f"BLOCKED: no {BASELINE} found, so there is nothing to compare the scan with.")
        print("Create one with: python scripts/scan_secrets.py --update")
        return 1
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ScanError(f"cannot read {BASELINE} ({error})") from error

    print(
        f"Scanning {len(files)} files git would commit "
        "(tracked, staged, and untracked but not ignored) for secrets..."
    )
    denylist = load_denylist(root)
    present = [name for name in files if os.path.lexists(root / name)]
    missing = set(files) - set(present)
    staged = staged_blobs(root, missing)

    hits = path_findings(files, denylist)
    hits += pattern_findings(present, root, denylist)
    # A file that is gone from disk is still committed from the index, where it
    # is read just below. Anything else that vanished was not scanned at all.
    gone = missing - {path for _, path in staged}
    hits += [(name, 0, UNREADABLE_RULE) for name in gone]
    for _, path, content in read_blobs(staged, root):
        name = f"{path} (staged version)"
        if content is None:
            hits.append((name, 0, TOO_LARGE_RULE))
        else:
            hits.extend(scan_text(name, decode_text(content), denylist))
    new = findings(entropy_report(present, root)) - findings(baseline)

    nested = nested_repositories(present, root)
    if nested:
        print(
            f"Note: {len(nested)} nested repositor(ies) not scanned; git records a commit id "
            f"for them, not their files: {', '.join(nested)}"
        )
    status = _report(hits, new, "what git would commit")
    if status == 0:
        print("No new secrets detected.")
    return status


def default_history(root: Path) -> list[str]:
    """Every commit reachable from HEAD, a local branch or a tag."""
    revisions = ["--branches", "--tags"]
    if git_succeeds("rev-parse", "--verify", "--quiet", "HEAD^{commit}", cwd=root):
        revisions.insert(0, "HEAD")
    return revisions


def push_revisions(lines: Iterable[str], remote: str, root: Path) -> list[list[str]]:
    """Turn the lines git gives a pre-push hook into `git rev-list` arguments.

    Each line is `<local ref> <local id> <remote ref> <remote id>`. A push
    publishes everything reachable from the local id that the remote does not
    have yet. Only the remote being pushed to counts: commits that are already
    on some other remote are still new to this one.
    """
    known = [f"--remotes={remote}"] if REMOTE_NAME.fullmatch(remote or "") else []
    selections = []
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 4 or not all(OBJECT_ID.fullmatch(fields[i]) for i in (1, 3)):
            raise ScanError("cannot parse the refs git passed to the pre-push hook")
        local_id, remote_id = fields[1], fields[3]
        if set(local_id) == {"0"}:
            continue  # Deleting a remote branch publishes nothing.
        exclude = list(known)
        if set(remote_id) != {"0"} and git_succeeds(
            "cat-file", "-e", f"{remote_id}^{{commit}}", cwd=root
        ):
            exclude.append(remote_id)
        selections.append([local_id, "--not", *exclude] if exclude else [local_id])
    return selections


def history_findings(
    selections: Iterable[Sequence[str]], root: Path, denylist: Sequence[str] = ()
) -> tuple[list[Hit], int]:
    """Scan every file version the selected commits introduce.

    Returns the findings and the number of file versions read. A finding is
    named `path@object-id`, because the file may no longer exist in any tree.
    """
    hits: list[Hit] = []
    seen: set[str] = set()
    count = 0
    for revisions in selections:
        objects = [item for item in history_objects(revisions, root) if item[0] not in seen]
        seen.update(object_id for object_id, _ in objects)
        for object_id, path, content in read_blobs(objects, root):
            count += 1
            name = f"{path}@{object_id[:12]}"
            hits.extend((name, 0, rule) for _, _, rule in path_findings([path], denylist))
            if content is None:
                hits.append((name, 0, TOO_LARGE_RULE))
            else:
                hits.extend(scan_text(name, decode_text(content), denylist))
    return hits, count


def check_history(selections: Sequence[Sequence[str]], root: Path, where: str) -> int:
    """Scan the file versions introduced by the selected commits."""
    hits, count = history_findings(selections, root, load_denylist(root))
    if count == 0:
        print(f"No new file versions in {where}.")
        return 0
    print(f"Scanned {count} file version(s) in {where} for secrets.")
    status = _report(hits, (), where, history=True)
    if status == 0:
        print(f"No secrets detected in {where}.")
    return status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan what git would commit or push for secrets.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update", action="store_true", help="regenerate the baseline")
    mode.add_argument(
        "--history",
        nargs="*",
        metavar="REVISION",
        help="scan the commits of these revisions or ranges (default: all local branches and tags)",
    )
    mode.add_argument(
        "--pre-push",
        nargs="?",
        const="",
        metavar="REMOTE",
        help="scan the working tree and the commits being pushed; reads pre-push lines on stdin",
    )
    args = parser.parse_args(argv)
    if args.history and any(revision.startswith("-") for revision in args.history):
        parser.error("--history takes revisions or ranges, not options")

    try:
        # A file name the console cannot encode must not crash the report.
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

    try:
        # Read the pushed refs before anything else can touch standard input.
        pushed = sys.stdin.read().splitlines() if args.pre_push is not None else []
        root = repo_root()
        if args.update:
            return update_baseline(root)
        if args.history is not None:
            return check_history([args.history or default_history(root)], root, "history")
        status = check(root)
        if args.pre_push is not None:
            selections = push_revisions(pushed, args.pre_push, root)
            status = max(status, check_history(selections, root, "the commits being pushed"))
        return status
    except ScanError as error:
        print("\nBLOCKED: the secret scan could not be completed, so nothing is known to be clean.")
        print(f"  {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
