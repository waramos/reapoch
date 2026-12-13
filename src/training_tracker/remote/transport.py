"""Where a remote store is, and the command that reaches it.

A remote is a URL:

    ssh://[user@]host[:port]/path/to/store     the user's own `ssh` client
    colab://SESSION/path/to/store              a Google Colab session, through
                                               `colab ssh -s SESSION -- CMD`

`~` at the start of the path is the remote user's home (`ssh://lab/~/.training-tracker`).
`?python=NAME` chooses the remote interpreter (default `python3`), and
`?identity=PATH` the key `ssh -i` or `colab ssh -i` uses.

Rules this module keeps (docs/remote.md):

- SSH is the only transport, and it is the user's own. `ssh` runs with
  `BatchMode=yes`, so it fails instead of prompting where nobody can answer;
  host-key checking is left as the user configured it.
- No command is built by pasting strings together. The remote command line is
  produced by `remote_command`, one quoting function, from an argument list.
- A host or session that could be read as an option (a leading `-`) is refused.
"""

from __future__ import annotations

import ipaddress
import re
import shlex
import sys
from dataclasses import dataclass
from urllib.parse import parse_qs, unquote, urlsplit

KINDS = ("ssh", "colab", "local")

# Runs on the remote side. The request line and the agent's source follow on
# standard input, so nothing but this fixed text is ever quoted into a command.
BOOTSTRAP = (
    "import json,sys;"
    "r=json.loads(sys.stdin.buffer.readline());"
    "s=sys.stdin.buffer.read(int(r['agent_bytes'])).decode('utf-8');"
    "g={'__name__':'tt_agent'};"
    "exec(compile(s,'tt_agent','exec'),g);"
    "g['main'](r)"
)

_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,252}")
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,63}")
_SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_PYTHON = re.compile(r"(?:[A-Za-z0-9]|/|~/)[A-Za-z0-9._/-]{0,127}")
_MAX_PATH = 1024


@dataclass(frozen=True)
class Remote:
    """A parsed remote URL. `name` is the settings entry it came from, if any."""

    kind: str
    store: str
    host: str = ""
    user: str = ""
    port: int | None = None
    session: str = ""
    python: str = "python3"
    identity: str = ""
    name: str = ""

    def label(self) -> str:
        if self.kind == "ssh":
            host = f"[{self.host}]" if ":" in self.host else self.host
            target = f"{self.user}@{host}" if self.user else host
            return f"ssh://{target}{f':{self.port}' if self.port else ''}{self.store}"
        if self.kind == "colab":
            return f"colab://{self.session}{self.store}"
        return f"local:{self.store}"

    def command(self) -> list[str]:
        """The argument list that starts the agent on the remote side."""
        program = [self.python, "-c", BOOTSTRAP]
        if self.kind == "ssh":
            destination = f"{self.user}@{self.host}" if self.user else self.host
            port = ["-p", str(self.port)] if self.port else []
            key = ["-i", self.identity] if self.identity else []
            # The remote is not trusted, whatever the user's own ssh settings forward. And
            # a pull starts no connection that outlives it: a master the person opened is
            # still used, but one started here would hold the pipes after ssh has gone.
            return ["ssh", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
                    "-o", "ControlMaster=no", "-o", "ControlPersist=no", *port, *key,
                    "--", destination,
                    remote_command(program)]  # fmt: skip
        if self.kind == "colab":
            key = ["-i", self.identity] if self.identity else []
            return ["colab", "ssh", "-s", self.session, *key, "--", remote_command(program)]
        # A store on this machine (another disk, a mounted share): no shell at all.
        return [sys.executable if self.python == "python3" else self.python, "-c", BOOTSTRAP]


def remote_command(argv: list[str]) -> str:
    """One POSIX shell line that runs `argv` exactly, whatever characters it holds.

    The remote side of `ssh` and `colab ssh` runs its command through a shell,
    so every argument is quoted here and nowhere else.
    """
    if not argv:
        raise ValueError("an empty command")
    return " ".join(
        '"$HOME"/' + shlex.quote(part[2:])
        if i == 0 and part.startswith("~/")
        else shlex.quote(part)
        for i, part in enumerate(argv)
    )


def _path(raw: str) -> str:
    path = unquote(raw)
    if not path or len(path) > _MAX_PATH or "\x00" in path or "\n" in path:
        raise ValueError("the store path is missing or unusable")
    if path.startswith("/~"):
        path = path[1:]  # ssh://host/~/x means ~/x on the remote
    return path


def parse_url(url: str, name: str = "") -> Remote:
    """Parse a remote URL. Raises ValueError, naming the problem, for anything else."""
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("a remote must be a URL")
    parts = urlsplit(url.strip())
    if parts.scheme not in KINDS:
        raise ValueError(f"a remote URL starts with {', '.join(k + '://' for k in KINDS)}")
    query = parse_qs(parts.query, strict_parsing=False)
    python = (query.get("python") or ["python3"])[0]
    if not _PYTHON.fullmatch(python):
        raise ValueError("?python= must name an interpreter, such as python3")
    if set(query) - {"python", "identity"}:
        raise ValueError("the URL options are ?python= and ?identity=")
    identity = (query.get("identity") or [""])[0]
    if identity and (identity.startswith("-") or len(identity) > _MAX_PATH
                     or any(c in identity for c in "\x00\n")):  # fmt: skip
        raise ValueError("?identity= must be the path of a key file")
    if parts.scheme == "ssh":
        host, user = parts.hostname or "", unquote(parts.username or "")
        ipv6 = False
        if ":" in host and "[" in parts.netloc:
            try:
                ipaddress.IPv6Address(host)
                ipv6 = True
            except ValueError:
                pass
        if not ipv6 and not _HOST.fullmatch(host):
            raise ValueError("an ssh remote needs a host name that does not start with '-'")
        if user and not _USER.fullmatch(user):
            raise ValueError("the ssh user name is unusable")
        if parts.password:
            raise ValueError("a remote URL never holds a password; ssh uses your keys")
        try:
            port = parts.port
        except ValueError:
            raise ValueError("the ssh port is not a number from 1 to 65535") from None
        return Remote("ssh", _path(parts.path), host=host, user=user, port=port, python=python,
                      identity=identity, name=name)  # fmt: skip
    if parts.scheme == "colab":
        session = parts.netloc
        if not _SESSION.fullmatch(session):
            raise ValueError("a colab remote needs a session name that does not start with '-'")
        return Remote("colab", _path(parts.path), session=session, python=python,
                      identity=identity, name=name)  # fmt: skip
    return Remote("local", _path(parts.netloc + parts.path), python=python, name=name)
