"""The source archive holds every repository file that the tests in it read by path.

The archive ships `tests/`, so those tests must find what they open when they are run
from an unpacked archive. They reach a file as `Path(__file__).resolve().parents[1] /
"NAME"`, or through a module-level name bound to such a path. This test follows those
expressions through every test module and checks each path against the archive's
include list in pyproject.toml. Where a test joins a variable onto a folder that the
archive does not ship whole, the scan cannot tell which file it means, so JOINED_NAMES
says. Nothing is built: building an archive can need the network.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

# Looked at only to tell a checkout from an unpacked archive; the tests that need it skip.
NOT_SHIPPED = {".git"}

# The file that each join of a variable onto such a folder reads, keyed by test module and
# expression. None stands for files that git lists; those tests skip outside a checkout.
JOINED_NAMES = {
    "test_packaging.py: ROOT / version_path": "src/training_tracker/__init__.py",
    "test_packaging.py: ROOT / readme_rel": "docs/pypi.md",
    "test_secret_scan.py: REPO_ROOT / BASELINE": ".secrets.baseline",
    "test_secret_scan.py: REPO_ROOT / name": None,
}

# The scan must find these, or it is looking in the wrong place.
KNOWN_READS = {
    "CHANGELOG.md",
    ".githooks/pre-push",
    ".secrets.baseline",
    "scripts/remote_check/job.py",
}


def _evaluate(node: ast.expr, names: dict[str, PurePosixPath], here: PurePosixPath):
    """The repository-relative path an expression stands for, or None if it is not one."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "Path":
            only = node.args[0] if len(node.args) == 1 and not node.keywords else None
            return here if isinstance(only, ast.Name) and only.id == "__file__" else None
        if isinstance(func, ast.Attribute) and func.attr in {"resolve", "absolute"}:
            return _evaluate(func.value, names, here)
        return None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = _evaluate(node.value, names, here)
        return base.parent if base is not None and base.parts else None
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "parents"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        base = _evaluate(node.value.value, names, here)
        if base is None or node.slice.value >= len(base.parents):
            return None  # outside the repository
        return base.parents[node.slice.value]
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and isinstance(node.right, ast.Constant)
        and isinstance(node.right.value, str)
    ):
        base = _evaluate(node.left, names, here)
        return base / node.right.value if base is not None else None
    return None


def paths_named_in(source: str, here: PurePosixPath) -> tuple[set[str], set[tuple[str, str]]]:
    """What a module at `here` reads from the repository, as far as its source shows.

    The first set holds the paths it names in full, as `a / "b"` expressions. The second
    holds its joins of anything else onto a repository folder, as the folder and the
    expression's source, because the scan cannot tell which file those stand for.
    """
    tree = ast.parse(source)
    names: dict[str, PurePosixPath] = {}
    for statement in tree.body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            path = _evaluate(statement.value, names, here)
            if path is not None:
                names[statement.targets[0].id] = path
    divisions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
    ]
    # `a / "b" / "c"` holds `a / "b"`; only the whole expression names what is read.
    inner = {id(node.left) for node in divisions}
    found: set[str] = set()
    joins: set[tuple[str, str]] = set()
    for node in divisions:
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
            path = _evaluate(node, names, here) if id(node) not in inner else None
            if path is not None and path.parts:
                found.add(path.as_posix())
        else:
            folder = _evaluate(node.left, names, here)
            if folder is not None:
                joins.add((folder.as_posix(), ast.unparse(node)))
    return found, joins


def test_the_scan_follows_names_and_parents():
    source = (
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[1]\n"
        'EXAMPLE_DIR = ROOT / "examples" / "lausanne_mra"\n'
        "HERE = Path(__file__).parent\n"
        "def test(tmp_path, name):\n"
        '    (EXAMPLE_DIR.parents[1] / "CHANGELOG.md").read_text()\n'
        '    (HERE / "fixtures" / "x.json").read_text()\n'
        '    (tmp_path / "AGENTS.md").write_text("")\n'
        "    (tmp_path / name).write_text('')\n"
        "    (EXAMPLE_DIR / name).read_text()\n"
        '    (ROOT / name / "notes.md").read_text()\n'
        '    Path(__file__).resolve().parents[2] / "outside"\n'
    )
    found, joins = paths_named_in(source, PurePosixPath("tests/test_example.py"))
    assert found == {"examples/lausanne_mra", "CHANGELOG.md", "tests/fixtures/x.json"}
    assert joins == {("examples/lausanne_mra", "EXAMPLE_DIR / name"), (".", "ROOT / name")}


def test_the_source_archive_holds_what_its_tests_read():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        pyproject = tomllib.load(stream)
    sdist = pyproject["tool"]["hatch"]["build"]["targets"]["sdist"]
    include = [entry.strip("/") for entry in sdist["include"]]
    project = pyproject["project"]
    # hatchling adds these to every source archive, whatever the include list says.
    always = {"pyproject.toml", ".gitignore", project["readme"], *project["license-files"]}

    def shipped(path: str) -> bool:
        return path in always or any(path == e or path.startswith(e + "/") for e in include)

    readers: dict[str, list[str]] = {}
    unexplained = []
    for module in sorted((ROOT / "tests").glob("*.py")):
        here = PurePosixPath(module.relative_to(ROOT).as_posix())
        found, joins = paths_named_in(module.read_text(encoding="utf-8"), here)
        for path in found:
            readers.setdefault(path, []).append(module.name)
        for folder, expression in joins:
            if shipped(folder):
                continue  # whatever the variable holds, the archive has its folder whole
            key = f"{module.name}: {expression}"
            if key not in JOINED_NAMES:
                unexplained.append(key)
            elif JOINED_NAMES[key] is not None:
                readers.setdefault(JOINED_NAMES[key], []).append(module.name)
    assert unexplained == [], "say in JOINED_NAMES which file each of these reads"
    assert KNOWN_READS <= set(readers)

    missing = {
        path: modules
        for path, modules in readers.items()
        if path.split("/")[0] not in NOT_SHIPPED and not shipped(path)
    }
    assert missing == {}, "add these to [tool.hatch.build.targets.sdist] include"
