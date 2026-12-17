"""Regression tests for the secret scanner.

detect-secrets alone misses provider-prefixed keys in `.env`-style files: its
keyword plugin expects quoted values and its entropy plugin skips prefixed
tokens. The pattern layer closes that gap, and these tests keep it closed.

They also pin down the ways a scan can pass without having scanned: nothing
listed, git missing, a file in an encoding the scanner cannot read, and a secret
that is out of sight because a later commit deleted it.
"""

import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNER_PATH = REPO_ROOT / "scripts" / "scan_secrets.py"
HOOK_PATH = REPO_ROOT / ".githooks" / "pre-push"

# scripts/ is intentionally not a package (so the scanner stays copy-pasteable
# boilerplate), so load it by path.
_spec = importlib.util.spec_from_file_location("scan_secrets", SCANNER_PATH)
scan_secrets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan_secrets)

BASELINE = scan_secrets.BASELINE


def scan_file(tmp_path: Path, content: str, name: str = "sample.env") -> list[tuple]:
    target = tmp_path / name
    target.write_text(content, encoding="utf-8")
    return scan_secrets.pattern_findings([str(target)])


# Fake credentials used as test fixtures. Every one is assembled from pieces when
# the module is imported, so this file never holds a complete token for another
# scanner to match, and each line carries `pragma: allowlist secret` so that
# scanning THIS file does not flag the pieces. The assembled values are written
# to temp files WITHOUT the pragma, so detection is genuinely exercised.
FAKE_PK = "SERVICE_API_KEY=pk_" + "9f3e7a1c5b2d8e4f" * 4  # pragma: allowlist secret
FAKE_STRIPE = "STRIPE=sk_" + "live_" + "9f3e7a1c5b2d8e4f6a0c"  # pragma: allowlist secret
FAKE_GITHUB = "GH=ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"  # pragma: allowlist secret
FAKE_AWS = "AWS_ACCESS_KEY_ID=" + "AKIA" + "IOSFODNN7EXAMPLE"  # pragma: allowlist secret
FAKE_GOOGLE = "GOOGLE=AIza" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R"  # pragma: allowlist secret
FAKE_PRIVKEY = "-----BEGIN OPENSSH " + "PRIVATE KEY-----"  # pragma: allowlist secret
FAKE_ASSIGN = 'api_key = "' + "a1B2c3D4e5F6" + 'g7H8i9J0k1L2"'  # pragma: allowlist secret


# --- the pattern layer ---------------------------------------------------------


@pytest.mark.parametrize(
    "content,rule",
    [
        (FAKE_PK, "pk-prefixed-key"),
        (FAKE_STRIPE, "stripe-secret-key"),
        (FAKE_GITHUB, "github-token"),
        (FAKE_AWS, "aws-access-key-id"),
        (FAKE_GOOGLE, "google-api-key"),
        (FAKE_PRIVKEY, "private-key-block"),
        (FAKE_ASSIGN, "secret-assignment"),
    ],
)
def test_catches_real_secret_shapes(tmp_path, content, rule):
    hits = scan_file(tmp_path, content)
    assert hits, f"{rule} was not detected"
    assert hits[0][2] == rule


def test_ignores_placeholders(tmp_path):
    content = "\n".join(
        [
            "SERVICE_API_KEY=",
            "API_KEY=your_key_here",
            "SECRET=changeme",
            "TOKEN=<your-token>",
        ]
    )
    assert scan_file(tmp_path, content) == []


def test_ignores_env_var_interpolation(tmp_path):
    """A reference to an environment variable is not a secret."""
    content = "\n".join(
        [
            '"Authorization": "Bearer ${API_TOKEN}"',
            'api_key = "${SERVICE_API_KEY}"',
            "password: $DATABASE_PASSWORD_FROM_THE_ENVIRONMENT",
        ]
    )
    assert scan_file(tmp_path, content, name="sample.json") == []


def test_allowlist_pragma_suppresses(tmp_path):
    assert scan_file(tmp_path, FAKE_PK), "precondition: flagged without pragma"
    assert scan_file(tmp_path, FAKE_PK + "  # pragma: allowlist secret") == []


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-8-sig"])
def test_catches_secrets_in_other_encodings(tmp_path, encoding):
    """UTF-16 read as UTF-8 has a NUL between characters, so nothing used to match."""
    target = tmp_path / "sample.env"
    target.write_text("first line\n" + FAKE_GITHUB + "\n", encoding=encoding)
    assert scan_secrets.pattern_findings([str(target)]) == [(str(target), 2, "github-token")]


def test_file_that_cannot_be_read_is_reported_not_skipped(tmp_path):
    missing = str(tmp_path / "gone.env")
    assert scan_secrets.pattern_findings([missing]) == [(missing, 0, "unreadable-file")]


def test_file_too_large_to_scan_is_reported_not_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(scan_secrets, "MAX_SCAN_BYTES", 16)
    target = tmp_path / "big.bin"
    target.write_bytes(b"x" * 17)
    assert scan_secrets.pattern_findings([str(target)]) == [(str(target), 0, "too-large-to-scan")]


# --- file names and the local deny-list ----------------------------------------


def test_machine_local_and_credential_files_are_forbidden_by_name():
    forbidden = [
        "tt.local.toml",
        "conf/site.local.toml",
        "tt.local.toml.bak",
        ".env",
        ".ENV",
        "web/.env.production",
        "keys/id_ed25519",
        "deploy/server.pem",
        ".npmrc",
        ".secrets.local",
        ".tt/runs/r1/meta.json",
        "examples/.tt-home/index.sqlite",
    ]
    allowed = [
        "tt.toml",
        "tt.local.example.toml",
        "docs/config.example.toml",
        "sample.env",
        ".secrets.baseline",
        "src/training_tracker/launcher/envspec.py",
        "src/training_tracker/tt/keys.py",
    ]
    hits = scan_secrets.path_findings(forbidden + allowed)
    assert [name for name, _, _ in hits] == forbidden
    assert {rule for _, _, rule in hits} == {"forbidden-file"}


def test_local_deny_list_matches_text_and_names_whatever_the_case(tmp_path):
    (tmp_path / scan_secrets.DENYLIST).write_text("# identifiers\n\nExampleUser\n", "utf-8")
    denylist = scan_secrets.load_denylist(tmp_path)
    assert denylist == ["exampleuser"]

    # The allowlist pragma does not excuse a personal identifier.
    text = "nothing here\ncwd = /home/EXAMPLEUSER/project  # pragma: allowlist secret\n"
    assert scan_secrets.scan_text("notes.md", text, denylist) == [
        ("notes.md", 2, "local-deny-list")
    ]
    assert scan_secrets.path_findings(["docs/exampleuser.md", "docs/api.md"], denylist) == [
        ("docs/exampleuser.md", 0, "local-deny-list")
    ]
    assert scan_secrets.load_denylist(tmp_path / "no-such-directory") == []


def test_local_deny_list_refuses_entries_that_would_match_everything(tmp_path):
    (tmp_path / scan_secrets.DENYLIST).write_text("ab\n", "utf-8")
    with pytest.raises(scan_secrets.ScanError):
        scan_secrets.load_denylist(tmp_path)


# --- baseline portability --------------------------------------------------------


def test_findings_compare_paths_with_forward_slashes():
    """A baseline written on Windows must match a scan on Linux."""
    windows = {"results": {"tests\\test_x.py": [{"hashed_secret": "abc"}]}}
    linux = {"results": {"tests/test_x.py": [{"hashed_secret": "abc"}]}}
    assert scan_secrets.findings(windows) == scan_secrets.findings(linux)
    assert scan_secrets.findings(windows) == {("tests/test_x.py", "abc")}


def test_committed_baseline_is_portable():
    raw = (REPO_ROOT / BASELINE).read_bytes()
    assert b"\r" not in raw, "the baseline must have LF line endings"
    assert raw.endswith(b"\n")
    report = json.loads(raw)
    assert "generated_at" not in report, "a timestamp makes every regeneration a change"
    for filename, secrets in report["results"].items():
        assert "\\" not in filename
        assert all(secret["filename"] == filename for secret in secrets)


# --- the real checkout -----------------------------------------------------------


def git_out(cwd: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def require_checkout() -> None:
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")


def test_real_repo_is_clean():
    """Nothing git would commit from this checkout holds a detectable secret."""
    require_checkout()
    files = scan_secrets.candidate_files(REPO_ROOT)
    assert "scripts/scan_secrets.py" in files, "the listing must include untracked files"
    assert scan_secrets.path_findings(files) == []
    present = [name for name in files if (REPO_ROOT / name).exists()]
    assert scan_secrets.pattern_findings(present, REPO_ROOT) == []


def test_pre_push_hook_is_posix_shell_with_lf_endings():
    raw = HOOK_PATH.read_bytes()
    assert raw.startswith(b"#!/bin/sh\n")
    assert b"\r" not in raw, "a CRLF hook does not run"
    assert b"scripts/scan_secrets.py" in raw and b"--pre-push" in raw
    require_checkout()
    attributes = git_out(REPO_ROOT, "check-attr", "eol", "--", ".githooks/pre-push", BASELINE)
    assert ".githooks/pre-push: eol: lf" in attributes
    assert f"{BASELINE}: eol: lf" in attributes


def test_pre_push_hook_is_executable_in_git():
    """git on Linux and macOS skips a hook without the executable bit, with only a hint."""
    require_checkout()
    entry = git_out(REPO_ROOT, "ls-files", "--stage", "--", ".githooks/pre-push")
    if not entry:
        pytest.skip("the hook is not staged or committed yet")
    assert entry.split()[0] == "100755", (
        "the hook is recorded without its executable bit; "
        "fix with: git add --chmod=+x .githooks/pre-push"
    )


def run_hook(tmp_path: Path, pixi_exit: int | None, stdin: str = "", remote: str = "origin"):
    """Run the hook with a stand-in `pixi` that records its arguments and standard input."""
    shell = shutil.which("sh")
    if shell is None:
        pytest.skip("no POSIX shell on PATH")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    if pixi_exit is not None:
        # Shell built-ins only, so the stand-in needs nothing else on PATH.
        stand_in = fake_bin / "pixi"
        stand_in.write_text(
            "#!/bin/sh\n"
            'printf "%s\\n" "$@" > "$HOOK_LOG/args"\n'
            'while IFS= read -r line; do printf "%s\\n" "$line"; done > "$HOOK_LOG/stdin"\n'
            f"exit {pixi_exit}\n",
            encoding="utf-8",
            newline="\n",
        )
        stand_in.chmod(0o755)
    # PATH holds the stand-in and nothing else, so a real pixi cannot be found.
    env = {
        "PATH": str(fake_bin),
        "HOME": (tmp_path / "home").as_posix(),
        "HOOK_LOG": tmp_path.as_posix(),
    }
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return subprocess.run(
        [shell, str(HOOK_PATH), remote, "https://example.invalid/repo.git"],
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        check=False,
    )


def test_pre_push_hook_hands_the_pushed_refs_to_the_scanner(tmp_path):
    refs = "refs/heads/main " + "1" * 40 + " refs/heads/main " + "0" * 40 + "\n"
    result = run_hook(tmp_path, pixi_exit=0, stdin=refs)
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = (tmp_path / "args").read_text(encoding="utf-8").split()
    assert arguments == [
        "run",
        "--frozen",
        "python",
        "scripts/scan_secrets.py",
        "--pre-push",
        "origin",
    ]
    assert (tmp_path / "stdin").read_text(encoding="utf-8") == refs


@pytest.mark.parametrize("remote", ["https://example.invalid/repo.git?x=$(id)", "-o"])
def test_pre_push_hook_drops_a_remote_that_is_not_a_plain_name(tmp_path, remote):
    result = run_hook(tmp_path, pixi_exit=0, remote=remote)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "args").read_text(encoding="utf-8").split()[-1] == "--pre-push"


def test_pre_push_hook_blocks_when_the_scan_fails_or_cannot_run(tmp_path):
    failed = run_hook(tmp_path, pixi_exit=1)
    assert failed.returncode == 1
    assert "BLOCKED" in failed.stdout
    shutil.rmtree(tmp_path / "bin")
    no_pixi = run_hook(tmp_path, pixi_exit=None)
    assert no_pixi.returncode == 1
    assert "BLOCKED" in no_pixi.stdout


# --- throwaway repositories ------------------------------------------------------


def isolate_git(monkeypatch, tmp_path: Path) -> None:
    """Keep git away from the user's configuration, identity and enclosing repositories."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    empty_config = tmp_path / "gitconfig"
    empty_config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """An empty git repository in a temp directory, which is also the working directory."""
    isolate_git(monkeypatch, tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    git_out(root, "init", "--quiet", "--initial-branch=main")
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def no_entropy_layer(monkeypatch):
    """Stand in for detect-secrets, which costs seconds per run, with an empty report."""
    scanned: list[str] = []

    def fake_scan(files, root=None):
        scanned.extend(files)
        return {"results": {}}

    monkeypatch.setattr(scan_secrets, "scan", fake_scan)
    return scanned


def commit(root: Path, message: str) -> str:
    git_out(root, "add", "--all")
    git_out(root, "commit", "--quiet", "--message", message)
    return git_out(root, "rev-parse", "HEAD")


def write_clean_tree(root: Path) -> None:
    (root / "README.md").write_text("hello\n", encoding="utf-8")
    (root / BASELINE).write_text("{}\n", encoding="utf-8")


def push_line(local_id: str, remote_id: str | None = None) -> io.StringIO:
    remote_id = remote_id or "0" * len(local_id)
    return io.StringIO(f"refs/heads/main {local_id} refs/heads/main {remote_id}\n")


# --- a scan that did not happen must not pass ------------------------------------


def test_blocks_outside_a_git_repository(tmp_path, monkeypatch, capsys):
    isolate_git(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    assert scan_secrets.main([]) != 0
    assert "BLOCKED" in capsys.readouterr().out


def test_blocks_when_git_cannot_be_run(repo, monkeypatch, capsys):
    write_clean_tree(repo)
    monkeypatch.setenv("PATH", str(repo))
    assert scan_secrets.main([]) != 0
    assert "cannot run git" in capsys.readouterr().out


def test_blocks_when_git_lists_nothing(repo, capsys):
    assert scan_secrets.main([]) != 0
    assert "nothing to scan" in capsys.readouterr().out


def test_blocks_without_a_baseline(repo, no_entropy_layer, capsys):
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    assert scan_secrets.main([]) == 1
    assert BASELINE in capsys.readouterr().out


# --- everything git would commit is scanned --------------------------------------


def test_lists_untracked_files_but_not_ignored_ones(repo):
    (repo / ".gitignore").write_text("ignored.env\n", encoding="utf-8")
    (repo / "untracked.env").write_text(FAKE_PK + "\n", encoding="utf-8")
    (repo / "ignored.env").write_text(FAKE_PK + "\n", encoding="utf-8")
    (repo / "sub").mkdir()
    # git quotes and escapes a non-ASCII name unless asked for raw names.
    (repo / "sub" / "ключ.env").write_text(FAKE_AWS + "\n", encoding="utf-8")

    files = scan_secrets.candidate_files(repo)
    assert files == [".gitignore", "sub/ключ.env", "untracked.env"]
    assert sorted(scan_secrets.pattern_findings(files, repo)) == [
        ("sub/ключ.env", 1, "aws-access-key-id"),
        ("untracked.env", 1, "pk-prefixed-key"),
    ]


def test_listing_covers_the_whole_repository_from_a_subdirectory(repo, monkeypatch):
    (repo / "top.txt").write_text("x\n", encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / "inner.txt").write_text("x\n", encoding="utf-8")
    monkeypatch.chdir(repo / "sub")
    assert scan_secrets.candidate_files(scan_secrets.repo_root()) == ["sub/inner.txt", "top.txt"]


def test_untracked_secret_blocks_the_scan(repo, no_entropy_layer, capsys):
    write_clean_tree(repo)
    assert scan_secrets.main([]) == 0
    (repo / "notes.env").write_text(FAKE_PK + "\n", encoding="utf-8")  # never `git add`ed
    assert scan_secrets.main([]) == 1
    assert "notes.env:1  [pk-prefixed-key]" in capsys.readouterr().out


def test_forbidden_file_blocks_the_scan_whatever_it_contains(repo, no_entropy_layer, capsys):
    write_clean_tree(repo)
    (repo / "tt.local.toml").write_text('store = "D:/venvs/example"\n', encoding="utf-8")
    assert scan_secrets.main([]) == 1
    assert "tt.local.toml  [forbidden-file]" in capsys.readouterr().out


def test_staged_secret_is_found_after_the_file_on_disk_was_cleaned(repo, no_entropy_layer, capsys):
    write_clean_tree(repo)
    target = repo / "settings.env"
    target.write_text(FAKE_PK + "\n", encoding="utf-8")
    git_out(repo, "add", "settings.env")
    target.write_text("SERVICE_API_KEY=\n", encoding="utf-8")  # cleaned, but not staged again

    assert scan_secrets.pattern_findings(["settings.env"], repo) == []
    assert scan_secrets.main([]) == 1
    assert "settings.env (staged version):1  [pk-prefixed-key]" in capsys.readouterr().out

    target.unlink()  # deleted on disk, still staged
    assert scan_secrets.main([]) == 1
    assert "settings.env (staged version):1  [pk-prefixed-key]" in capsys.readouterr().out


def test_tracked_file_deleted_from_disk_does_not_block_a_clean_scan(repo, no_entropy_layer):
    """Its content is read from the index, so it is neither unscanned nor an error."""
    write_clean_tree(repo)
    commit(repo, "start")
    (repo / "README.md").unlink()
    assert scan_secrets.main([]) == 0


def test_deny_list_match_is_reported_without_echoing_the_string(repo, no_entropy_layer, capsys):
    write_clean_tree(repo)
    (repo / ".gitignore").write_text(scan_secrets.DENYLIST + "\n", encoding="utf-8")
    (repo / scan_secrets.DENYLIST).write_text("exampleuser\n", encoding="utf-8")
    (repo / "notes.md").write_text("run from /home/ExampleUser/project\n", encoding="utf-8")
    assert scan_secrets.main([]) == 1
    output = capsys.readouterr().out
    assert "notes.md:1  [local-deny-list]" in output
    assert "exampleuser" not in output.casefold()


def test_baseline_is_kept_out_of_the_entropy_layer_only(repo, no_entropy_layer, capsys):
    """Its hashes look like secrets to detect-secrets, but it is no place to hide one."""
    write_clean_tree(repo)
    (repo / "docs").mkdir()
    (repo / "docs" / BASELINE).write_text("{}\n", encoding="utf-8")
    assert scan_secrets.main([]) == 0
    assert BASELINE not in no_entropy_layer
    assert {"README.md", f"docs/{BASELINE}"} <= set(no_entropy_layer)

    (repo / BASELINE).write_text('{"note": "' + FAKE_GITHUB + '"}\n', encoding="utf-8")
    assert scan_secrets.main([]) == 1
    assert f"{BASELINE}:1  [github-token]" in capsys.readouterr().out


def require_detect_secrets() -> None:
    # The pixi environments have it; tests run from the source archive may not.
    if shutil.which("detect-secrets") is None:
        pytest.skip("detect-secrets is not installed")


def test_entropy_layer_reads_utf16_and_writes_a_portable_baseline(repo, capsys):
    """One real detect-secrets run: it skips UTF-16 unless the file is transcoded for it."""
    require_detect_secrets()
    (repo / "sub").mkdir()
    (repo / "sub" / "wide.txt").write_text(FAKE_GITHUB + "\n", encoding="utf-16")
    assert scan_secrets.main(["--update"]) == 0

    raw = (repo / BASELINE).read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    report = json.loads(raw)
    assert "generated_at" not in report
    assert list(report["results"]) == ["sub/wide.txt"]
    assert "GitHub Token" in {secret["type"] for secret in report["results"]["sub/wide.txt"]}


def _short_name(path: Path) -> str | None:
    """The 8.3 name Windows also knows a path by, or None where there is none."""
    if os.name != "nt":
        return None
    import ctypes

    buffer = ctypes.create_unicode_buffer(1024)
    length = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer))
    short = buffer.value if 0 < length < len(buffer) else ""
    return short if short and short.lower() != str(path).lower() else None


def test_entropy_layer_reads_utf16_when_the_temporary_directory_has_a_short_name(
    repo, tmp_path, monkeypatch
):
    """Windows often gives the temporary directory by a short name: `C:\\Users\\LONGNA~1\\...`.

    detect-secrets then took the UTF-8 copy of a UTF-16 file for a file outside
    the directory it was started in and skipped it, so the file was not scanned
    and the scan still passed.
    """
    long_name = tmp_path / "a temporary directory with a long name"
    long_name.mkdir()
    short = _short_name(long_name)
    if short is None:
        pytest.skip("no short names on this system or volume")
    require_detect_secrets()
    monkeypatch.setattr(scan_secrets.tempfile, "tempdir", short)
    (repo / "wide.txt").write_text(FAKE_GITHUB + "\n", encoding="utf-16")
    report = scan_secrets.entropy_report(["wide.txt"], repo)
    assert list(report["results"]) == ["wide.txt"]


# --- history ---------------------------------------------------------------------


def test_secret_deleted_by_a_later_commit_is_found_in_history(
    repo, no_entropy_layer, monkeypatch, capsys
):
    write_clean_tree(repo)
    first = commit(repo, "start")
    (repo / "old.env").write_text("first line\n" + FAKE_PK + "\n", encoding="utf-8")
    added = commit(repo, "add settings")
    (repo / "old.env").unlink()
    head = commit(repo, "remove settings")

    # The tree is clean, which is all the scanner used to look at.
    assert scan_secrets.main([]) == 0
    capsys.readouterr()

    assert scan_secrets.main(["--history"]) == 1
    assert re.search(r"old\.env@[0-9a-f]{12}:2  \[pk-prefixed-key\]", capsys.readouterr().out)
    assert scan_secrets.main(["--history", f"{added}..{head}"]) == 0

    # A first push of the branch publishes all three commits.
    monkeypatch.setattr(sys, "stdin", push_line(head))
    assert scan_secrets.main(["--pre-push", "origin"]) == 1
    assert re.search(r"old\.env@[0-9a-f]{12}:2  \[pk-prefixed-key\]", capsys.readouterr().out)

    # The remote branch is at the first commit: the secret is still on its way.
    monkeypatch.setattr(sys, "stdin", push_line(head, first))
    assert scan_secrets.main(["--pre-push", "origin"]) == 1

    # The remote already has the commit that added it: nothing new is published.
    monkeypatch.setattr(sys, "stdin", push_line(head, added))
    assert scan_secrets.main(["--pre-push", "origin"]) == 0

    # Commits that are on one remote are still new to another.
    git_out(repo, "update-ref", "refs/remotes/origin/main", head)
    monkeypatch.setattr(sys, "stdin", push_line(head))
    assert scan_secrets.main(["--pre-push", "origin"]) == 0
    monkeypatch.setattr(sys, "stdin", push_line(head))
    assert scan_secrets.main(["--pre-push", "public"]) == 1


def test_forbidden_file_is_found_in_history(repo):
    write_clean_tree(repo)
    (repo / "tt.local.toml").write_text('store = "D:/venvs/example"\n', encoding="utf-8")
    commit(repo, "add local settings")
    (repo / "tt.local.toml").unlink()
    commit(repo, "remove local settings")

    hits, count = scan_secrets.history_findings([["HEAD"]], repo)
    assert count == 3
    assert [(name.split("@")[0], line, rule) for name, line, rule in hits] == [
        ("tt.local.toml", 0, "forbidden-file")
    ]


def test_pre_push_lines_become_revision_selections(repo):
    write_clean_tree(repo)
    head = commit(repo, "start")
    zero = "0" * len(head)
    lines = [
        f"refs/heads/main {head} refs/heads/main {zero}",
        f"(delete) {zero} refs/heads/old {head}",
        "",
    ]
    assert scan_secrets.push_revisions(lines, "origin", repo) == [
        [head, "--not", "--remotes=origin"]
    ]
    # A URL is not a remote name, so nothing is assumed to be published already.
    assert scan_secrets.push_revisions(lines, "https://example.invalid/r.git", repo) == [[head]]
    # A remote id this clone does not have cannot be excluded.
    unknown = [f"refs/heads/main {head} refs/heads/main {'1' * len(head)}"]
    assert scan_secrets.push_revisions(unknown, "", repo) == [[head]]
    with pytest.raises(scan_secrets.ScanError):
        scan_secrets.push_revisions(["not what git sends"], "origin", repo)


def test_history_of_a_repository_without_commits_is_empty_not_an_error(repo, capsys):
    assert scan_secrets.main(["--history"]) == 0
    assert "No new file versions" in capsys.readouterr().out
