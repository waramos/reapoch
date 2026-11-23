"""`tt agent`: locate and install the packaged skills for coding agents.

Standard library only.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from .. import __version__
from ..envs import scaffold
from .guard import AGENT_REFUSAL_CODE, require_yes

# One text for both: what `tt project new` writes and what `tt agent template` prints.
PROJECT_TEMPLATE = scaffold.AGENTS_MD


def cmd_template(_args: argparse.Namespace) -> int:
    """Print the project instructions without writing any files."""
    print(PROJECT_TEMPLATE, end="")
    return 0


def skills_dir() -> Path:
    """Return the directory holding the packaged agent skill folders."""
    packaged = Path(__file__).resolve().parents[1] / "skills"
    if packaged.is_dir():
        return packaged
    # Editable installs and source checkouts keep the single copy at <repo>/skills.
    repo_root = Path(__file__).resolve().parents[3]
    checkout = repo_root / "skills"
    if (repo_root / "pyproject.toml").is_file() and checkout.is_dir():
        return checkout
    raise FileNotFoundError("packaged skills directory was not found")


def _skill_folders(source: Path) -> list[Path]:
    folders = sorted(
        (entry for entry in source.iterdir() if entry.is_dir() and (entry / "SKILL.md").is_file()),
        key=lambda entry: entry.name,
    )
    if not folders:
        raise FileNotFoundError(f"no skill folders found in {source}")
    return folders


def _stamp_skill(text: str, version: str) -> str:
    """Stamp SKILL.md content with the tool version outside YAML front matter."""
    body = text.rstrip("\r\n")
    # Strict skill front-matter parsers reject unrecognised keys, so use a trailing comment.
    return f"{body}\n\n<!-- reapoch-version: {version} -->\n"


def _payload_for(src_file: Path, relative: Path) -> bytes:
    if relative == Path("SKILL.md"):
        return _stamp_skill(src_file.read_text(encoding="utf-8"), __version__).encode("utf-8")
    return src_file.read_bytes()


def _plan_install(
    source: Path, dest_root: Path, *, force: bool
) -> tuple[list[tuple[str, Path, bytes]], list[Path]]:
    """Compute file actions and conflicts before anything is written."""
    plan: list[tuple[str, Path, bytes]] = []
    conflicts: list[Path] = []
    for skill_dir in _skill_folders(source):
        target_skill_dir = dest_root / skill_dir.name
        if os.path.lexists(target_skill_dir) and (
            target_skill_dir.is_symlink() or not target_skill_dir.is_dir()
        ):
            conflicts.append(target_skill_dir)
            continue
        for src_file in sorted(skill_dir.rglob("*")):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(skill_dir)
            if "__pycache__" in rel.parts:
                continue
            dst_file = target_skill_dir / rel
            # Preflight every component before any file is written, including --force.
            components = [dst_file, *dst_file.parents]
            if not dst_file.resolve().is_relative_to(dest_root.resolve()) or any(
                p.is_symlink() or getattr(p, "is_junction", lambda: False)() for p in components
            ):
                raise SystemExit(f"tt agent install: refusing linked or escaping path {dst_file}")
            payload = _payload_for(src_file, rel)
            if os.path.lexists(dst_file):
                if dst_file.is_symlink() or dst_file.is_dir():
                    conflicts.append(dst_file)
                elif dst_file.read_bytes() == payload:
                    plan.append(("unchanged", dst_file, payload))
                elif force:
                    plan.append(("overwrite", dst_file, payload))
                else:
                    conflicts.append(dst_file)
            else:
                plan.append(("write", dst_file, payload))
    return plan, conflicts


def cmd_path(_args: argparse.Namespace) -> int:
    """Print the directory containing the packaged skill folders."""
    try:
        path = skills_dir().resolve()
    except FileNotFoundError as exc:
        raise SystemExit(f"tt agent path: {exc}") from None
    print(path)
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    """Copy the packaged skill folders into `--to PATH`."""
    from .cli import _tilde

    dest_root = Path(os.path.expanduser(args.to))
    if os.path.lexists(dest_root) and (dest_root.is_symlink() or not dest_root.is_dir()):
        raise SystemExit(_tilde(f"tt agent install: {dest_root} is not a directory"))

    try:
        source = skills_dir()
    except FileNotFoundError as exc:
        raise SystemExit(f"tt agent install: {exc}") from None

    plan, conflicts = _plan_install(source, dest_root, force=args.force)
    if conflicts:
        if len(conflicts) == 1:
            raise SystemExit(
                _tilde(
                    f"tt agent install: {conflicts[0]} already exists and differs; "
                    "pass --force to overwrite"
                )
            )
        lines = ["tt agent install: existing files differ (pass --force to overwrite):"]
        lines.extend(f"  {_tilde(path)}" for path in conflicts)
        raise SystemExit("\n".join(lines))

    if (
        args.force
        and not args.dry_run
        and any(action == "overwrite" for action, _, _ in plan)
        and not require_yes(
            args,
            "tt agent install --force",
            f"overwrite differing skill files in {_tilde(dest_root)}",
        )
    ):
        return AGENT_REFUSAL_CODE

    for action, dst_file, payload in plan:
        if args.dry_run:
            verb = "unchanged" if action == "unchanged" else f"would {action}"
            print(f"{verb} {_tilde(dst_file)}")
            continue
        if action == "unchanged":
            print(f"unchanged {_tilde(dst_file)}")
            continue
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_bytes(payload)
        verb = "wrote" if action == "write" else "overwrote"
        print(f"{verb} {_tilde(dst_file)}")

    print()
    print("Optional lines to paste into your AGENTS.md:")
    print("  Use `tt` (`reapoch`) to inspect and run training experiments (`tt --help`).")
    print(
        f"  Agent skills are installed in {_tilde(dest_root)}: "
        "`reapoch-read` (read-only) and `reapoch-run` (runs commands)."
    )
    print("  `tt agent template` prints a full project AGENTS.md template.")
    return 0


def register(sub: Any) -> None:
    parser = sub.add_parser(
        "agent",
        help="locate and install the packaged skills for coding agents",
        epilog=("examples:\n  tt agent path\n  tt agent install --to .claude/skills --dry-run"),
    )
    actions = parser.add_subparsers(dest="action", required=True)

    p = actions.add_parser(
        "template",
        help="print a full project AGENTS.md template",
        epilog="example:\n  tt agent template > AGENTS.md",
    )
    p.set_defaults(func=cmd_template)

    p = actions.add_parser(
        "path",
        help="print where the packaged skill folders live",
        epilog="example:\n  tt agent path",
    )
    p.set_defaults(func=cmd_path)

    p = actions.add_parser(
        "install",
        help="copy the packaged skill folders into an agent's skills directory",
        description=(
            "Copy the packaged skill folders (`reapoch-read` and `reapoch-run`) into "
            "PATH, stamping each SKILL.md with the installed `tt` version. Never "
            "writes outside PATH and never edits AGENTS.md or agent settings."
        ),
        epilog=(
            "examples:\n"
            "  tt agent install --to .claude/skills --dry-run\n"
            "  tt agent install --to .claude/skills --force"
        ),
    )
    p.add_argument(
        "--to",
        required=True,
        metavar="PATH",
        help="destination skills directory",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print what would be written without creating or modifying files",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing files that differ",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="confirm overwriting existing skill files with --force in agent mode",
    )
    p.set_defaults(func=cmd_install)
