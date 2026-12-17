"""The dashboard server: REST API, live event stream, and the built frontend.

It binds to 127.0.0.1 and has no authentication. Every write goes to a file in
the run directory, never only to the database, so run directories stay the
source of truth. See ARCHITECTURE.md §13 and docs/api.md.

Three things stand in for authentication. Requests addressed to another host
name, and requests sent by a page on another site, are refused. Artifacts are
served as inert files, because a run can be imported from a bundle that someone
else made. Responses leave out the details that identify this machine: they
are what people screenshot and paste.

The server starts no program for a request unless it was started with
`tt serve --allow-actions`, which lets the dashboard create environments and
start their interpreters. Those routes are in `envs_api.py`.
"""

from __future__ import annotations

import asyncio
import getpass
import json
import math
import re
import shutil
import socket
import sys
import threading
import webbrowser
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from .. import __version__, settings
from .._util import json_line, now, read_json, safe_join
from ..envs import JobManager
from ..launcher import queue as job_queue
from ..paths import queue_dir, runs_dir, tt_home
from ..probes.hardware import system_info
from ..probes.metrics import metric_metadata
from ..store import analysis as analysis_store
from ..store import grid, lineage, prices, regions, registry
from ..store._daycache import cache_only
from ..store.compare import SUMMARY_VERSION, _object, compare, timing_breakdown
from ..store.control import cancel_stop, request_stop
from ..store.energy import (
    account_payload,
    configured_energy_settings,
    coverage,
    energy_account,
    gpu_energy,
    used_gpu,
)
from ..store.layout import valid_run_id
from ..store.reader import RunReader, _number, _texts, is_run_dir
from ..store.shareable import (
    is_absolute_path,
    shareable_argv,
    shareable_environment,
    shareable_launch,
    shareable_name,
    shareable_provenance,
    shareable_status,
    shareable_text,
)
from ..store.summary import summarize
from . import dashboard, envs_api
from .indexer import Indexer

STATIC_DIR = Path(__file__).parent / "static"
# `localhost.` is the same name written in full; a browser sends it as it was typed.
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "localhost.", "[::1]", "::1"}
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Sent with every response.
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}
# The dashboard and the API load nothing from, and send nothing to, another origin.
_PAGE_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self'; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)
# Artifacts are untrusted content. Opened in a tab, one may not run script, load
# anything, or act as the dashboard's origin.
_ARTIFACT_CSP = "default-src 'none'; sandbox"
# The only artifacts a browser may display. Each gets a fixed media type, chosen
# from the extension and never guessed from the content. Everything else,
# including SVG and HTML, is a download.
_INLINE_ARTIFACT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
}

_FALLBACK_PAGE = """<!doctype html><meta charset="utf-8"><title>Reapoch</title>
<body style="font-family:system-ui;max-width:40rem;margin:4rem auto;line-height:1.5">
<h1>Reapoch</h1>
<p>The API is running, but the dashboard has not been built.</p>
<p>Build it with <code>pixi run -e web web-install</code> then
<code>pixi run -e web web-build</code>, or use the API at <a href="/api/runs">/api/runs</a>.</p>
"""


def _clean(value: Any, redact: Callable[[str], str] | None = None) -> Any:
    """JSON has no NaN or infinity; send null instead.

    `redact` rewrites every string, a mapping's keys included: a path is as readable as
    the name of a setting as it is as its value.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value if redact is None else redact(value)
    if isinstance(value, dict):
        if redact is None:
            return {k: _clean(v) for k, v in value.items()}
        names = {k: redact(k) if isinstance(k, str) else k for k in value}
        # Two names can redact to one. Neither is dropped: the later one is numbered, with
        # a number that is no other entry's name before or after redaction.
        taken = set(value) | set(names.values())
        shown: dict[Any, Any] = {}
        for k, v in value.items():
            key = names[k]
            count = 1
            while key in shown:
                count += 1
                key = f"{names[k]} ({count})"
                if key in taken:
                    key = names[k]
            taken.add(key)
            shown[key] = _clean(v, redact)
        return shown
    if isinstance(value, (list, tuple)):
        return [_clean(v, redact) for v in value]
    return value


def _dump(content: Any, redact: Callable[[str], str] | None = None) -> str:
    def fallback(value: Any) -> str:
        return str(value) if redact is None else redact(str(value))

    return json.dumps(_clean(content, redact), default=fallback, separators=(",", ":"))


class SafeJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return _dump(content).encode("utf-8")


# --- keeping machine details out of responses --------------------------------
#
# Two layers. Fields known to hold a local path, a host name or a process id
# are dropped or cut down by the rules in `store/shareable.py`, which are the
# rules `tt export` applies; the `_public_*` functions below fit them to the
# shapes this API returns. Free text (log tails, failure messages, config
# values, notes) cannot be listed field by field, so every string in every
# JSON response also goes through a `_Redactor`.

# Between two parts of a path: either slash, also doubled, and also
# percent-encoded, as an address writes them.
_SEP = r"(?:[\\/]|%5[Cc]|%2[Ff])+"
# How a path on a Windows drive begins when a tool of Git Bash, WSL or Cygwin
# writes it: `/c/Users`, `/mnt/c/Users`, `/cygdrive/c/Users`.
_MOUNTS = ("/", "/mnt/", "/cygdrive/")
# Home directories of any user on any system: a run in the store may have been
# made on another machine, and the log of an environment job is whatever a
# package manager printed. The last segment is the user name.
_PROFILE_DIR = re.compile(
    r"(?i)(?:"
    r"(?<!\w)[a-z](?::|%3a)" + _SEP + r"(?:users|documents and settings)"  # C:\Users
    # /home and /Users at the start of a path, but not the host of scheme://home/...
    r"|(?<![\w.~/\\-])(?!(?<=:)//(?!/))" + _SEP + r"(?:home|users)"
    # The same directory on a Windows drive, below a mount: /c/Users, /mnt/c/Users.
    r"|(?<![\w.~/\\-])/(?:mnt/|cygdrive/)?[a-z]/users"
    r")" + _SEP + r"[^\\/:*?\"<>|\[\];=,+\s]+"
)


def _path_pattern(path: str) -> str | None:
    """A pattern for `path` written with either separator, single, doubled or encoded."""
    parts = [re.escape(part) for part in re.split(r"[\\/]+", path) if part]
    if not parts:
        return None
    lead = _SEP if path[0] in "\\/" else ""
    return r"(?<![\w.~-])" + lead + _SEP.join(parts) + r"(?![\w-])(?!\.\w)"


def _below_a_mount(path: str) -> list[str]:
    """A path on a Windows drive as Git Bash, WSL and Cygwin write it: `/c/Users/...`."""
    if len(path) < 3 or path[1] != ":" or not path[0].isalpha() or path[2] not in "\\/":
        return []
    return [mount + path[0].lower() + path[2:] for mount in _MOUNTS]


def _directory_pattern(directory: Path | None) -> re.Pattern[str] | None:
    """Matches an absolute directory as it was given and with links resolved."""
    if directory is None:
        return None
    spellings = {str(directory.absolute())}
    try:
        spellings.add(str(directory.resolve()))
    except OSError:
        pass
    spellings.update([mounted for text in spellings for mounted in _below_a_mount(text)])
    patterns = [_path_pattern(text) for text in sorted(spellings, key=len, reverse=True)]
    patterns = [pattern for pattern in patterns if pattern]
    return re.compile("|".join(patterns), re.IGNORECASE) if patterns else None


class _Redactor:
    """Rewrites text so that it does not say where things are on this machine.

    The store directory becomes `<store>` and home directories, which end in a
    user name, become `~`. Other paths are left alone: they do not identify
    anyone, and a config value such as a dataset directory is worth reading.
    """

    def __init__(self, store: Path) -> None:
        try:
            home = Path.home()
        except (RuntimeError, OSError):
            home = None
        self._store = _directory_pattern(store)
        self._home = _directory_pattern(home)

    def __call__(self, text: str) -> str:
        if "/" not in text and "\\" not in text and "%" not in text:
            return text
        if self._store is not None:
            text = self._store.sub("<store>", text)
        if self._home is not None:
            text = self._home.sub("~", text)
        return _PROFILE_DIR.sub("~", text)


def _public_provenance(provenance: Any) -> dict[str, Any]:
    """Provenance as an export would share it, with a package count for the package list."""
    public = shareable_provenance(dashboard.provenance(provenance))
    environment = public.get("environment")
    if isinstance(environment, dict):
        environment.setdefault("package_count", len(environment.pop("packages", None) or []))
    return public


def _public_status(status: Any) -> dict[str, Any]:
    # The end of stderr stays: the dashboard shows the log itself, and both go
    # through the redactor like any other free text.
    return dashboard.status(shareable_status(status, keep_log_excerpt=True))


def _public_row(row: Any) -> Any:
    """A run row whose environment is a name, never a directory, and whose failure
    message has no directory in it either."""
    if not isinstance(row, dict):
        return row
    shown = dashboard.row(row)
    if "environment" in shown:
        shown["environment"] = shareable_name(shown["environment"])
    failure = shown.get("failure")
    if isinstance(failure, dict) and "message" in failure:
        shown["failure"] = {**failure, "message": shareable_text(failure["message"])}
    return shown


def _public_version(version: dict[str, Any]) -> dict[str, Any]:
    """A registered model version without where it is kept or where its environment is."""
    shown = dashboard.model(version)
    shown.pop("path", None)
    lineage_block = shown.get("lineage")
    if isinstance(lineage_block, dict) and isinstance(lineage_block.get("environment"), dict):
        shown["lineage"] = {
            **lineage_block,
            "environment": shareable_environment(lineage_block["environment"]),
        }
    return shown


def _public_event(event: Any) -> Any:
    if not isinstance(event, dict):
        return event
    shown = dict(event)
    if "command" in shown:
        shown["command"] = shareable_argv(shown["command"])
    failure = shown.get("failure")
    if isinstance(failure, dict):
        shown["failure"] = {
            key: shareable_text(text) if key in ("message", "traceback") else text
            for key, text in failure.items()
        }
    # Free text an integration recorded, and where it said a file was.
    for key in ("message", "traceback", "reason"):
        if isinstance(shown.get(key), str):
            shown[key] = shareable_text(shown[key])
    if isinstance(shown.get("path"), str):
        shown["path"] = shareable_name(shown["path"])
    if shown.get("type") == "environment_changed":
        # Recorded as the environment's directory when that is how it was given.
        for key in ("previous", "current"):
            if key in shown:
                shown[key] = shareable_name(shown[key])
    return shown


def _public_events(events: list[Any]) -> list[Any]:
    return [_public_event(event) for event in events]


def _dashboard_events(events: list[Any]) -> list[dict[str, Any]]:
    return _public_events(
        [
            event
            for event in events
            if isinstance(event, dict)
            and isinstance(event.get("type"), str)
            and _number(event.get("t")) is not None
        ]
    )


def _host_name(host: str) -> str | None:
    """The name in a `Host` header without its port, or None when it is not well formed.

    A port is ASCII digits and nothing else. An IPv6 address is in brackets and holds
    colons of its own, so `[::1]` has no port and `::1:2` is no name at all. What is not
    well formed is no loopback name: `[::1]:example.invalid` is refused, not read as `[::1]`.
    """

    def port(text: str) -> bool:
        return text.isascii() and text.isdigit()

    if "@" in host:
        return None  # a name does not come with a user
    if host.startswith("["):
        address, bracket, rest = host.partition("]")
        good = bracket and len(address) > 1 and (not rest or (rest[0] == ":" and port(rest[1:])))
        return address + bracket if good else None
    name, colon, number = host.rpartition(":")
    if not colon:
        return host or None
    return name if name and port(number) and ":" not in name else None


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    """A queue job without its working directory, environment directories or credentials.

    The file of a waiting job keeps the real command and sweep values, because
    the worker has to run them. They are replaced here, on the way out.
    """
    public = {
        k: v for k, v in job_queue.without_credentials(dashboard.job(job)).items() if k != "cwd"
    }
    if "request" in public:
        public["request"] = shareable_launch(public["request"])
    return public


def _public_message(message: dict[str, Any]) -> dict[str, Any]:
    """A live message, treated like the same data in a response."""
    if message.get("type") == "run" and "row" in message:
        return {**message, "row": _public_row(message["row"])}
    if message.get("type") == "events" and isinstance(message.get("records"), list):
        return {**message, "records": _dashboard_events(message["records"])}
    return message


# --- request checks -----------------------------------------------------------


def _refuse(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status_code)


def _refusal(request: Request, loopback_only: bool) -> JSONResponse | None:
    """The response for a request that must not reach a route, or None.

    There are no credentials to steal, so the risk is a page on another site
    making the user's browser send a request. Clients that are not browsers
    send none of the headers checked here and are let through.
    """
    headers = request.headers
    host = (headers.get("host") or "").lower()
    # Refuse requests addressed to another host name. This stops a web page
    # on another origin from reaching the API through DNS rebinding.
    if loopback_only and _host_name(host) not in _LOOPBACK_HOSTS:
        return _refuse(403, "host not allowed")

    changes_state = request.method not in _SAFE_METHODS
    # Browsers say where a request comes from. Only the dashboard itself
    # (`same-origin`) and the address bar (`none`) may use the API; reading it
    # is refused as well, because some reads hash files or run git.
    site = (headers.get("sec-fetch-site") or "").strip().lower()
    if site not in ("", "same-origin", "none"):
        if changes_state or request.url.path.startswith("/api/"):
            return _refuse(403, "cross-site request refused")
    if not changes_state:
        return None

    source = headers.get("origin")
    whole_page = source is None
    if source is None:
        source = headers.get("referer")
    if source is not None:
        # Only what HTTP allows around a value is trimmed; anything else is looked at.
        text = source.strip(" \t")
        try:
            origin = urlsplit(text)
            origin_netloc = origin.netloc.lower()
            scheme = origin.scheme.lower()
            # The parser drops tabs and line breaks and an empty `?` or `#` before it
            # reads, so what it returns can look cleaner than what was sent. No address
            # holds a space or a control character, and an origin is a scheme, a name
            # and a port and nothing else (a referer is a page's address).
            if any(ch.isspace() or ch < " " or ch == "\x7f" for ch in text):
                scheme = ""
            if not whole_page and text.lower() != f"{scheme}://{origin_netloc}":
                scheme = ""
        except ValueError:
            origin_netloc = scheme = ""
        # The same strict reading as the Host header: a web origin, a well-formed name
        # and, if anything follows it, a port of digits.
        allowed = scheme in ("http", "https") and _host_name(origin_netloc) is not None
        if loopback_only:
            allowed = allowed and _host_name(origin_netloc) in _LOOPBACK_HOSTS
        else:  # reachable under any name, so the best available test is "same origin"
            allowed = allowed and bool(origin_netloc) and origin_netloc == host
        if not allowed:
            return _refuse(403, "cross-origin request refused")

    # A page on another site can send a body as a form or as plain text without
    # asking first. JSON needs a preflight request, which is never answered.
    length = (headers.get("content-length") or "0").strip()
    has_body = length != "0" or "transfer-encoding" in headers
    media_type = (headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if has_body and media_type != "application/json":
        return _refuse(415, "Content-Type must be application/json")
    return None


def _with_security_headers(response: Response) -> Response:
    for name, value in _SECURITY_HEADERS.items():
        response.headers[name] = value
    if "content-security-policy" not in response.headers:  # artifacts bring a stricter one
        response.headers["Content-Security-Policy"] = _PAGE_CSP
    return response


class Broadcaster:
    """Fans messages from the indexer thread out to connected event-stream clients."""

    def __init__(self) -> None:
        self._clients: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = set()
        self._lock = threading.Lock()

    def subscribe(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue]:
        client = (asyncio.get_running_loop(), asyncio.Queue(maxsize=1000))
        with self._lock:
            self._clients.add(client)
        return client

    def unsubscribe(self, client: tuple[asyncio.AbstractEventLoop, asyncio.Queue]) -> None:
        with self._lock:
            self._clients.discard(client)

    def publish(self, message: dict[str, Any]) -> None:
        with self._lock:
            clients = list(self._clients)
        for loop, queue in clients:
            try:
                loop.call_soon_threadsafe(self._offer, queue, message)
            except RuntimeError:
                self.unsubscribe((loop, queue))

    @staticmethod
    def _offer(queue: asyncio.Queue, message: dict[str, Any]) -> None:
        try:
            queue.put_nowait(message)
        except asyncio.QueueFull:
            pass  # a client that cannot keep up will refetch on its next update


@cache_only()
def energy_payload(reader: RunReader) -> dict[str, Any]:
    """Build the dashboard account and a bounded window of cached intervals."""
    cfg = configured_energy_settings()
    gpu = gpu_energy(reader)
    account = energy_account(gpu, reader=reader, **cfg)
    duration, ratio = coverage(reader, gpu)
    payload = account_payload(gpu, account, duration, ratio, used_gpu(reader.provenance()))
    payload.update(statements=account["statements"], hints=account["hints"])
    payload["price_description"] = prices.describe(account.get("live_price"))
    payload["mix_description"] = grid.sentence(account["grid"]) if account.get("grid") else None
    result = {"account": payload, "settings": cfg, "curve": None}
    if not gpu["measured"]:
        return result
    first, last = gpu["first_sample_t"], gpu["last_sample_t"]
    start, end = first - 3600, min(last + 3600, first - 3600 + 3 * 86400)
    plan = regions.resolve(payload["grid"]["region"]["code"]) if payload.get("grid") else None
    price_source = cfg["price_source"] or ((plan or {}).get("price") or {}).get("source")
    mix_source = (
        plan["mix"]["live"]["source"] if cfg["live"] and plan and plan["mix"]["live"] else None
    )
    curve = {"run": [first, last], "window": [start, end], "price": None, "mix": None}
    for quantity, source, provider in (("price", price_source, prices), ("mix", mix_source, grid)):
        if not source:
            continue
        rows = []
        metadata = {}
        day = datetime.fromtimestamp(start, UTC).date()
        while datetime.combine(day, datetime.min.time(), UTC).timestamp() < end:
            try:
                entry = provider.get_day(source, day)
            except ValueError:
                entry = None
            if entry:
                metadata = {k: entry.get(k) for k in ("currency", "kind")}
                for row in entry["intervals"]:
                    if row[0] < end and row[1] > start:
                        if quantity == "price":
                            metadata["currency"] = row[3]
                            rows.append([max(start, row[0]), min(end, row[1]), row[2]])
                        else:
                            rows.append(
                                [
                                    max(start, row[0]),
                                    min(end, row[1]),
                                    row[2],
                                    grid.interval_intensity(row, plan)["g_co2e_per_kwh"],
                                ]
                            )
            day += timedelta(days=1)
        if rows:
            curve[quantity] = {
                "intervals": sorted(rows, key=lambda row: row[0]),
                "source": source,
                **metadata,
            }
    result["curve"] = curve if curve["price"] or curve["mix"] else None
    return result


@cache_only()
def region_payload(code: str) -> dict[str, Any]:
    """Describe available levels and today's cached, time-weighted live mix."""
    from ..launcher.region_cli import _show

    plan = regions.resolve(code)
    mix = grid.yearly_mix(plan["mix"]["yearly"]["from"])
    today = None
    live = plan["mix"]["live"]
    day = datetime.now(UTC).date()
    entry = grid.get_day(live["source"], day, cache_only=True) if live else None
    if entry:
        rows = entry["intervals"]
        seconds = sum(r[1] - r[0] for r in rows)
        mean = {}
        for row in rows:
            for source, share in row[2].items():
                mean[source] = mean.get(source, 0) + share * (row[1] - row[0]) / seconds
        factors = [grid.interval_intensity(r, plan)["g_co2e_per_kwh"] for r in rows]
        intensity = (
            sum(f * (r[1] - r[0]) / seconds for f, r in zip(factors, rows, strict=True))
            if all(f is not None for f in factors)
            else None
        )
        today = {
            "date": str(day),
            "mean": mean,
            "g_co2e_per_kwh": intensity,
            "kind": sorted({r[4] or "estimated" for r in rows}),
            "complete": bool(entry.get("complete")),
            "fetched_at": entry.get("fetched_at"),
        }
    return {
        **plan,
        "yearly": mix,
        "provenance": regions.provenance(plan),
        "description": _show(plan),
        "levels": regions.levels(plan),
        "note": regions.find(plan["region"]["code"]).get("note"),
        "today": today,
    }


@cache_only()
def region_catalogue(actions: bool) -> dict[str, Any]:
    """List choices without map paths or provider requests."""
    cfg = configured_energy_settings()
    try:
        current = (
            regions.resolve(cfg["region"] or cfg["country"])["region"]
            if cfg["region"] or cfg["country"]
            else None
        )
    except ValueError:
        current = None
    nodes = regions.search("")
    countries = []
    for node in nodes:
        if node["level"] == "zone":
            continue
        plan = regions.resolve(node["code"])
        mix = grid.yearly_mix(plan["mix"]["yearly"]["from"])
        zones = []
        for zone in nodes:
            if zone["code"].startswith(node["code"] + "/"):
                zp = regions.resolve(zone["code"])
                zones.append(
                    {
                        "code": zone["code"],
                        "name": zone["name"],
                        "price": bool(zp["price"]),
                        "live": bool(zp["mix"]["live"]),
                    }
                )
        countries.append(
            {
                "code": node["code"],
                "name": node["name"],
                "zones": zones,
                "live": bool(plan["mix"]["live"]),
                "year": mix["year"],
                "g_co2e_per_kwh": plan["carbon"]["yearly"]["g_co2e_per_kwh"],
                "shares": {
                    kind: sum(
                        r["share"] for r in mix["sources"] if grid.SOURCES[r["source"]] == kind
                    )
                    for kind in ("fossil", "renewable", "nuclear")
                },
            }
        )
    return {
        "current": {k: current[k] for k in ("code", "name", "level")} if current else None,
        "live": cfg["live"],
        "actions": actions,
        "countries": sorted(countries, key=lambda n: n["name"]),
    }


def create_app(
    home: Path | None = None,
    poll_interval: float = 1.0,
    allow_any_host: bool = False,
    allow_actions: bool = False,
    programs: envs_api.Programs | None = None,
) -> FastAPI:
    """The dashboard server for one store.

    `allow_actions` is what `tt serve --allow-actions` turns on: the dashboard
    may then create environments and start their interpreters. Only the caller
    can turn it on: no setting and no environment variable is read for it. It
    is refused together with `allow_any_host`. `programs` are the tools found
    at start-up; left out, they are looked for when a route first needs them.
    """
    if allow_actions and allow_any_host:
        raise ValueError("actions are offered on a loopback address only")
    indexer = Indexer(home)
    broadcaster = Broadcaster()
    stop = threading.Event()
    store = Path(home) if home is not None else tt_home()
    redact = _Redactor(store)
    env_jobs = JobManager(store)

    class PublicJSONResponse(SafeJSONResponse):
        """JSON without non-finite numbers, the store path or home directories."""

        def render(self, content: Any) -> bytes:
            return _dump(content, redact).encode("utf-8")

    def poll_loop() -> None:
        while not stop.wait(poll_interval):
            try:
                for message in indexer.poll():
                    broadcaster.publish(_public_message(message))
            except Exception as exc:  # noqa: BLE001 - keep the server alive
                broadcaster.publish({"type": "error", "error": repr(exc)})

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # noqa: ANN202
        await asyncio.to_thread(indexer.poll, True)
        thread = threading.Thread(target=poll_loop, name="tt-indexer", daemon=True)
        thread.start()
        yield
        stop.set()
        # A package manager must not go on running after the dashboard is gone.
        await asyncio.to_thread(env_jobs.close)
        thread.join(timeout=5.0)
        indexer.close()

    app = FastAPI(
        title="Reapoch",
        version=__version__,
        lifespan=lifespan,
        default_response_class=PublicJSONResponse,
        # The interactive API pages load their scripts from a public CDN, which
        # the content security policy forbids and a local-first tool should not do.
        docs_url=None,
        redoc_url=None,
    )
    app.state.indexer = indexer

    @app.middleware("http")
    async def guard(request: Request, call_next):  # noqa: ANN001, ANN202
        response = _refusal(request, loopback_only=not allow_any_host)
        if response is None:
            with cache_only():
                response = await call_next(request)
        return _with_security_headers(response)

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        # An unhandled error is answered outside the middleware above.
        return _with_security_headers(_refuse(500, "internal error"))

    def reader_for(run_id: str) -> RunReader:
        # The id becomes a directory name. Only the shape `new_run_id()` makes
        # is looked up: on Windows `D:name` joined to runs/ is a path on
        # another drive, and `C:..` is the store itself.
        root = safe_join(runs_dir(home), run_id) if valid_run_id(run_id) else None
        if root is None or not is_run_dir(root):
            raise HTTPException(404, "no such run")
        return dashboard.DashboardReader(root)

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "version": __version__,
            # Only the directory's own name: where the store is stays out of the browser.
            "store_name": store.name,
            "now": now(),
            "hardware": system_info(),
        }

    def settings_payload(project: str | None = None) -> dict[str, Any]:
        effective = settings.load(quiet=True)
        overrides = settings.read_ui_overrides()
        checkpoints = effective.section("checkpoints")
        # The metric is the only unrestricted text in these tables. Never send
        # local paths or machine identifiers even if someone used them as its name.
        # A metric is named like `val/loss`: only an absolute path is cut down.
        metric = checkpoints["best_metric"]
        if is_absolute_path(metric):
            metric = shareable_name(metric)
        try:
            user = getpass.getuser()
        except Exception:  # noqa: BLE001 - no user name in a service or a bare container
            user = ""
        for identifier in (user, socket.gethostname()):
            if identifier:
                metric = re.sub(re.escape(identifier), "<redacted>", metric, flags=re.IGNORECASE)
        checkpoints["best_metric"] = metric
        try:
            free = shutil.disk_usage(store).free
        except OSError:
            free = None
        return {
            "ui": settings.effective_ui(project, store),
            "ui_defaults": settings.ui_defaults(),
            "overrides": {
                "global": overrides["global"],
                "project": overrides["projects"].get(project, {}),
            },
            "project_ui": settings.registered_project_ui(project, store) if project else {},
            "palettes": settings.PALETTES,
            "capture": effective.section("capture"),
            "checkpoints": checkpoints,
            "gc": effective.section("gc"),
            "layers": [
                {
                    "name": layer.name,
                    "exists": layer.exists,
                    "tracked": layer.tracked,
                    "trusted": layer.trusted,
                }
                for layer in effective.layers
            ],
            # Parser diagnostics and unknown keys can themselves contain private
            # text. The CLI can show those locally; the dashboard gets a notice.
            "warnings": [
                "A settings value or file was ignored; run tt config validate for details."
                for _ in effective.warnings
            ],
            "store_free_bytes": free,
            # Whether this dashboard may start anything: `tt serve --allow-actions`.
            "actions": allow_actions,
        }

    @app.get("/api/settings")
    def get_settings(project: str | None = None) -> dict[str, Any]:
        return settings_payload(project)

    @app.put("/api/settings/ui")
    def put_settings_ui(body: Any = Body(...)) -> dict[str, Any]:  # noqa: B008
        if not isinstance(body, dict) or set(body) - {"scope", "project", "values"}:
            raise HTTPException(400, ["body accepts only scope, project and values"])
        if "scope" not in body or "values" not in body:
            raise HTTPException(400, ["scope and values are required"])
        try:
            settings.write_ui_overrides(body["scope"], body.get("project"), body["values"])
        except settings.SettingsError as exc:
            raise HTTPException(400, exc.problems) from None
        except ValueError as exc:
            raise HTTPException(400, [str(exc)]) from None
        project = body.get("project") if body["scope"] == "project" else None
        return settings_payload(project)

    @app.get("/api/runs/{run_id}/energy")
    def run_energy(run_id: str) -> dict[str, Any]:
        return energy_payload(reader_for(run_id))

    @app.get("/api/regions")
    def get_regions() -> dict[str, Any]:
        return region_catalogue(allow_actions)

    @app.get("/api/regions/{code:path}")
    def get_region(code: str) -> dict[str, Any]:
        try:
            return region_payload(code)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from None

    @app.put("/api/settings/energy")
    def put_energy(body: Any = Body(...)) -> dict[str, Any]:  # noqa: B008
        from ..launcher.config_cli import write_setting

        if not allow_actions:
            raise HTTPException(
                403,
                "Use tt region set CODE and tt config set energy.live true in a terminal; "
                "dashboard changes require tt serve --allow-actions.",
            )
        if not isinstance(body, dict) or set(body) - {"region", "live"}:
            raise HTTPException(400, "body accepts only region and live")
        if "region" in body and not isinstance(body["region"], str):
            raise HTTPException(400, "region must be a string")
        if "live" in body and not isinstance(body["live"], bool):
            raise HTTPException(400, "live must be a boolean")
        try:
            values = dict(body)
            if values.get("region"):
                values["region"] = regions.resolve(values["region"])["region"]["code"]
            for key, value in values.items():
                write_setting("global", settings.global_config_path(), "energy." + key, value)
        except (ValueError, settings.SettingsError) as exc:
            raise HTTPException(400, str(exc)) from None
        return region_catalogue(allow_actions)

    @app.get("/api/projects")
    def projects() -> list[dict[str, Any]]:
        return indexer.projects()

    @app.get("/api/runs")
    def runs(
        project: str | None = None,
        state: str | None = None,
        q: str | None = None,
        archived: bool = False,
        limit: int = Query(200, ge=1, le=2000),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        rows, total = indexer.rows(project, state, q, archived, limit, offset)
        # A row indexed by an older summary (before `backend_status` existed,
        # or before the `failed` status) is read again from its directory.
        # Current rows are served from the index as before.
        rows = [
            _public_row(
                row
                if row.get("summary_version", 0) >= SUMMARY_VERSION
                else {**row, **summarize(reader_for(row["id"]))}
            )
            for row in rows
        ]
        metric_keys = sorted({k for row in rows for k in row.get("metrics", {})})
        param_keys = sorted({k for row in rows for k in row.get("params", {})})
        return {"runs": rows, "total": total, "metric_keys": metric_keys, "param_keys": param_keys}

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        reader = reader_for(run_id)
        system_keys = sorted({k for r in reader.system()[-50:] for k in _object(r.get("m"))})
        return {
            "run": _public_row({**(indexer.row(run_id) or {}), **summarize(reader)}),
            "config": reader.config(),
            # Paths, user, host and process ids stay out of the browser.
            "provenance": _public_provenance(reader.provenance()),
            "status": _public_status(reader.status()),
            "timing": timing_breakdown(reader),
            "checkpoints": dashboard.files(reader.checkpoints(), checkpoints=True),
            "artifacts": dashboard.files(reader.artifacts(), checkpoints=False),
            # The artifact manifest never lists the patch, and a dirty run need not have one.
            "patch_saved": lineage.patch_saved(reader),
            "events": _dashboard_events(reader.events()[-500:]),
            "metric_keys": indexer.metric_keys(run_id),
            "system_keys": system_keys,
            "system_metadata": metric_metadata(system_keys),
        }

    @app.get("/api/runs/{run_id}/metrics")
    def run_metrics(
        run_id: str, keys: str | None = None, max_points: int = Query(2000, ge=10, le=100000)
    ) -> dict[str, Any]:
        reader_for(run_id)
        wanted = [k for k in keys.split(",") if k] if keys else None
        return {"series": indexer.series(run_id, wanted, max_points)}

    @app.get("/api/runs/{run_id}/system")
    def run_system(run_id: str, max_points: int = Query(1000, ge=10, le=100000)) -> dict[str, Any]:
        reader_for(run_id)
        series = indexer.system_series(run_id, max_points)
        return {"series": series, "metadata": metric_metadata(series)}

    @app.get("/api/runs/{run_id}/timing")
    def run_timing(run_id: str) -> dict[str, Any]:
        """Raw samples and backend segments; breakdown's means use the current backend."""
        reader = reader_for(run_id)
        return {"records": reader.timing()[-2000:], "breakdown": timing_breakdown(reader)}

    @app.get("/api/runs/{run_id}/logs")
    def run_logs(
        run_id: str, stream: str = "stdout", tail: int = Query(65536, ge=1, le=4_000_000)
    ) -> dict[str, Any]:
        reader = reader_for(run_id)
        if stream not in ("stdout", "stderr"):
            raise HTTPException(400, "stream must be stdout or stderr")
        path = reader.paths.stderr if stream == "stderr" else reader.paths.stdout
        size = path.stat().st_size if path.is_file() else 0
        return {"text": reader.log_tail(stream, tail), "size": size}

    @app.get("/api/runs/{run_id}/artifacts/{artifact_path:path}")
    def run_artifact(run_id: str, artifact_path: str) -> FileResponse:
        # Refused: `..`, an absolute path, a drive letter, a device name, and a
        # link that leads out of the artifact directory.
        target = safe_join(reader_for(run_id).paths.artifacts_dir, artifact_path)
        if target is None or not target.is_file():
            raise HTTPException(404, "no such artifact")
        media_type = _INLINE_ARTIFACT_TYPES.get(target.suffix.lower())
        return FileResponse(
            target,
            media_type=media_type or "application/octet-stream",
            filename=target.name,
            content_disposition_type="inline" if media_type else "attachment",
            headers={
                "Content-Security-Policy": _ARTIFACT_CSP,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/runs/{run_id}/analysis")
    def run_analyses(run_id: str) -> list[dict[str, Any]]:
        return dashboard.analyses(analysis_store.list_results(reader_for(run_id).paths.root))

    @app.get("/api/runs/{run_id}/analysis/{name}")
    def run_analysis(run_id: str, name: str) -> dict[str, Any]:
        record = analysis_store.load_result(reader_for(run_id).paths.root, name)
        if record is None:
            raise HTTPException(404, "no such analysis result")
        return dashboard.analysis(record, name)

    @app.get("/api/runs/{run_id}/lineage")
    def run_lineage(run_id: str) -> dict[str, Any]:
        reader = reader_for(run_id)
        graph = lineage.lineage(reader, home)
        inputs = graph.get("inputs")
        if isinstance(inputs, dict) and "environment" in inputs:
            environment = shareable_environment(inputs["environment"])
            graph["inputs"] = {**inputs, "environment": environment}
        return dashboard.lineage({**graph, "ancestry": lineage.ancestry(reader, home)})

    @app.get("/api/runs/{run_id}/verify")
    def run_verify(run_id: str) -> dict[str, Any]:
        return lineage.verify(reader_for(run_id), home)

    @app.get("/api/runs/{run_id}/repro")
    def run_repro(run_id: str) -> dict[str, Any]:
        result = lineage.reproduce(reader_for(run_id))
        return {**result, "command": shareable_argv(_texts(result.get("command")))}

    @app.get("/api/compare")
    @cache_only()
    def compare_runs(runs: str) -> dict[str, Any]:
        ids = [r for r in runs.split(",") if r]
        if len(ids) < 2:
            raise HTTPException(400, "give at least two run ids")
        result = compare([reader_for(run_id) for run_id in ids])
        result["runs"] = [_public_row(row) for row in result["runs"]]
        for metric in result["metrics"]:
            metric["values"] = [
                dashboard.metric(v) if v is not None else None for v in metric["values"]
            ]
        for entry in result["declared"]["metrics"].values():
            entry["best"] = [
                best
                if best is None or _number(best.get("step")) is not None
                else {**best, "step": None}
                for best in entry["best"]
            ]
        for row in result["provenance"].get("environment", []):
            if row.get("key") == "name":
                row["values"] = [shareable_name(value) for value in row["values"]]
        return result

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(
        run_id: str,
        body: dict[str, Any] | None = Body(None),  # noqa: B008
    ) -> dict[str, Any]:
        reader = reader_for(run_id)
        body = body or {}
        if set(body) - {"kind", "cancel"}:
            raise HTTPException(400, "expected kind or cancel")
        if not isinstance(body.get("cancel", False), bool):
            raise HTTPException(400, "cancel must be a boolean")
        if body.get("cancel"):
            if "kind" in body:
                raise HTTPException(400, "kind and cancel are mutually exclusive")
            cancelled = cancel_stop(reader.paths.stop_file)
            return {"ok": True, "stop_requested": None, "cancelled": cancelled}
        kind = body.get("kind", "step")
        if kind not in ("step", "epoch"):
            raise HTTPException(400, "kind must be step or epoch")
        request_stop(reader.paths.stop_file, kind)
        return {"ok": True, "stop_requested": kind}

    @app.post("/api/runs/{run_id}/annotations")
    def annotate(run_id: str, change: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
        reader = reader_for(run_id)
        record: dict[str, Any] = {"t": now()}
        # Each type is checked, never converted: bool("false") is True, and str() of
        # anything else writes its Python text as a tag or a note.
        for key in ("tags", "add_tags", "remove_tags"):
            if key in change:
                tags = change[key]
                if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
                    raise HTTPException(400, f"{key} must be a list of strings")
                record[key] = [tag[:64] for tag in tags]
        if "note" in change:
            if not isinstance(change["note"], str):
                raise HTTPException(400, "note must be a string")
            record["note"] = change["note"][:20000]
        if "archived" in change:
            if not isinstance(change["archived"], bool):
                raise HTTPException(400, "archived must be a boolean")
            record["archived"] = change["archived"]
        if len(record) == 1:
            raise HTTPException(400, "nothing to change")
        with open(reader.paths.annotations, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json_line(record) + "\n")
        for message in indexer.poll(full=True):
            broadcaster.publish(_public_message(message))
        annotations = reader.annotations()
        return {**annotations, "tags": _texts(annotations["tags"])}

    @app.get("/api/queue")
    def queue_state() -> dict[str, Any]:
        lock = read_json(queue_dir(home) / "worker.lock") or {}
        worker = None
        # As the queue itself judges it: this machine's, and still the process that took it.
        if job_queue._holder_alive(lock, socket.gethostname()):
            worker = {"started": _number(lock.get("started"))}  # its process id and host stay here
        # The working directory is a local path; it stays out of the browser.
        jobs = [
            _public_job(job)
            for job in job_queue.list_jobs()
            if isinstance(job["id"], str)
            and job["state"] in ("queued", "running", "done", "failed", "stopped", "cancelled")
        ]
        return {"jobs": jobs, "worker": worker}

    @app.post("/api/queue/{job_id}/cancel")
    def queue_cancel(job_id: str) -> dict[str, Any]:
        # The command line accepts a unique id suffix. A browser must name the
        # job in full, so that a guessed character or two cannot cancel one.
        # A job id is made like a run id and names the job's file, so an id
        # of any other shape is not looked for.
        known = valid_run_id(job_id) and any(j["id"] == job_id for j in job_queue.list_jobs())
        if not known:
            raise HTTPException(404, "no such job")
        try:
            job = job_queue.cancel(job_id)
        except LookupError:
            raise HTTPException(404, "no such job") from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        return _public_job(job)

    @app.get("/api/models")
    def models() -> list[dict[str, Any]]:
        listed = []
        for model in registry.list_models(home):
            versions = [registry.get_model(model["name"], v, home) for v in model["versions"]]
            listed.append(
                {
                    "name": model["name"],
                    "versions": [
                        _public_version(ver)
                        for ver in versions
                        if _number(ver.get("step")) is not None
                    ],
                }
            )
        return listed

    envs_api.attach(
        app,
        store=store,
        actions=allow_actions,
        programs=programs,
        jobs=env_jobs,
        respond=PublicJSONResponse,
    )

    @app.get("/api/stream")
    async def stream(request: Request) -> StreamingResponse:
        client = broadcaster.subscribe()
        queue = client[1]

        async def generate():  # noqa: ANN202
            try:
                yield ": connected\n\n"
                while True:
                    try:
                        message = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": ping\n\n"  # keeps idle connections open
                        if await request.is_disconnected():
                            return
                        continue
                    yield f"data: {_dump(message, redact)}\n\n"
            finally:
                broadcaster.unsubscribe(client)

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(generate(), media_type="text/event-stream", headers=headers)

    if (STATIC_DIR / "index.html").is_file():
        if (STATIC_DIR / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

        @app.get("/{name}", include_in_schema=False)
        def static_file(name: str) -> FileResponse:
            target = safe_join(STATIC_DIR, name)
            if target is None or not target.is_file():
                raise HTTPException(404)
            return FileResponse(target)
    else:

        @app.get("/", include_in_schema=False)
        def index_fallback() -> HTMLResponse:
            return HTMLResponse(_FALLBACK_PAGE)

    return app


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    allow_actions: bool = False,
) -> int:
    import uvicorn

    # However the name was typed: `LOCALHOST` binds the same address as `localhost`, and
    # must not be taken for a public one, which would switch the Host check off.
    loopback = host.lower() in _LOOPBACK_HOSTS
    if allow_actions and not loopback:
        # Without authentication, anyone who can reach the address could use them.
        print(
            f"[tt] --allow-actions is refused together with --host {host}: a dashboard that "
            "can create environments and start their interpreters is offered on this machine "
            "only (127.0.0.1, localhost or ::1).",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if not loopback:
        print(
            f"[tt] WARNING: binding to {host}. The dashboard has no authentication; anyone "
            "who can reach this address can read your runs and stop them.",
            flush=True,
        )
    app = create_app(
        allow_any_host=not loopback,
        allow_actions=allow_actions,
        # Looked for now, once: a request can never make the server look again.
        programs=envs_api.find_programs(),
    )
    url_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    if ":" in url_host and not url_host.startswith("["):
        url_host = f"[{url_host}]"
    url = f"http://{url_host}:{port}"
    print(f"[tt] dashboard at {url}  (store: {tt_home()})", flush=True)
    if allow_actions:
        # The request checks stop web pages, not programs: said here, so that the
        # flag is not taken for more than it is on a machine other people use.
        print(
            "[tt] actions are on: this dashboard can create environments and start their "
            "interpreters. It has no password: any program on this machine, under any "
            "account, can ask it to do the same.",
            flush=True,
        )
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    # A dashboard tab holds the event stream open for as long as it lives, and
    # uvicorn waits for open connections when it is asked to stop: without a
    # limit, Ctrl+C leaves the server running until every tab is closed.
    uvicorn.run(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=3)
    return 0
