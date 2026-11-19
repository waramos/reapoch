"""Download, cache, split, pack, and synthesise arXiv and general-text data.

Standard library only so this module can be imported and tested without
PyTorch, Transformers, or Datasets installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_DEFAULT_QUERY = (
    "cat:math.* OR cat:physics.* OR cat:quant-ph OR cat:hep-th "
    "OR cat:cond-mat.* OR cat:astro-ph.* OR cat:gr-qc OR cat:math-ph"
)
# arXiv API Terms of Use require at most one request every 3 seconds on one connection.
ARXIV_MIN_INTERVAL_S = 3.1
ARXIV_CACHE_NAME = "arxiv_math_physics.jsonl"

WIKITEXT_ROWS_URL = "https://datasets-server.huggingface.co/rows"
GENERAL_CACHE_NAME = "wikitext2_test.jsonl"

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"
USER_AGENT = "reapoch-finetune-text-example/0.1 (CC0 metadata client)"

_ATOM_NS = "http://www.w3.org/2005/Atom"
_ARXIV_NS = "http://arxiv.org/schemas/atom"


def clean_text(text: str) -> str:
    """Collapse internal newlines and repeated whitespace into single spaces."""
    return " ".join(text.split())


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


class RateLimiter:
    """Enforce a minimum interval between sequential network requests."""

    def __init__(
        self,
        min_interval_s: float,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_interval_s = float(min_interval_s)
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_at: float | None = None

    def wait(self) -> None:
        """Sleep if needed so at least `min_interval_s` elapsed since the last call."""
        now = self._clock()
        if self._last_at is not None and self.min_interval_s > 0:
            remaining = self.min_interval_s - (now - self._last_at)
            if remaining > 0:
                self._sleep(remaining)
                now = self._clock()
        self._last_at = now


def parse_arxiv_atom(xml_bytes: bytes) -> list[dict[str, str]]:
    """Parse an arXiv Atom 1.0 response into (id, title, abstract, primary_category) records."""
    root = ET.fromstring(xml_bytes)
    entries: list[dict[str, str]] = []
    for entry in root.findall(f"{{{_ATOM_NS}}}entry"):
        raw_id = entry.findtext(f"{{{_ATOM_NS}}}id") or ""
        raw_title = entry.findtext(f"{{{_ATOM_NS}}}title") or ""
        raw_summary = entry.findtext(f"{{{_ATOM_NS}}}summary") or ""
        title = clean_text(raw_title)
        abstract = clean_text(raw_summary)
        if not title or not abstract:
            continue
        primary_el = entry.find(f"{{{_ARXIV_NS}}}primary_category")
        if primary_el is None:
            primary_el = entry.find(f"{{{_ATOM_NS}}}category")
        primary_category = primary_el.attrib.get("term", "") if primary_el is not None else ""
        entries.append(
            {
                "id": raw_id.strip(),
                "title": title,
                "abstract": abstract,
                "primary_category": primary_category.strip(),
            }
        )
    return entries


def _http_get(
    url: str,
    *,
    limiter: RateLimiter,
    urlopen: Callable[..., Any],
    sleep_fn: Callable[[float], None],
    timeout_s: float = 60.0,
    max_retries: int = 4,
) -> bytes:
    """Perform a rate-limited GET request with backoff on transient errors."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(max_retries + 1):
        limiter.wait()
        try:
            with urlopen(request, timeout=timeout_s) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                raise
            delay = max(limiter.min_interval_s, 3.0 * (2**attempt))
            sleep_fn(delay)
        except urllib.error.URLError:
            if attempt == max_retries:
                raise
            delay = max(limiter.min_interval_s, 3.0 * (2**attempt))
            sleep_fn(delay)
    raise RuntimeError("unreachable")  # pragma: no cover


def fetch_arxiv_records(
    num_records: int = 12000,
    *,
    query: str = ARXIV_DEFAULT_QUERY,
    page_size: int = 1000,
    min_interval_s: float = ARXIV_MIN_INTERVAL_S,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    max_retries: int = 4,
) -> list[dict[str, str]]:
    """Fetch deduplicated (id, title, abstract, primary_category) records from arXiv's API."""
    if num_records <= 0:
        raise ValueError("num_records must be positive")
    if page_size <= 0:
        raise ValueError("page_size must be positive")

    limiter = RateLimiter(min_interval_s, sleep_fn=sleep_fn, clock_fn=clock_fn)
    records: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    seen_abstracts: set[str] = set()
    start = 0

    # arXiv caps paged search results at 30,000 items per query.
    while len(records) < num_records and start < 30000:
        batch_size = min(page_size, 30000 - start)
        params = urllib.parse.urlencode(
            {
                "search_query": query,
                "start": start,
                "max_results": batch_size,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        payload = _http_get(
            f"{ARXIV_API_URL}?{params}",
            limiter=limiter,
            urlopen=urlopen,
            sleep_fn=sleep_fn,
            max_retries=max_retries,
        )
        page = parse_arxiv_atom(payload)
        if not page:
            break
        for item in page:
            title_key = item["title"].casefold()
            abstract_key = item["abstract"].casefold()
            item_id = item["id"]
            if (
                (item_id and item_id in seen_ids)
                or (title_key in seen_titles)
                or (abstract_key in seen_abstracts)
            ):
                continue
            if item_id:
                seen_ids.add(item_id)
            seen_titles.add(title_key)
            seen_abstracts.add(abstract_key)
            records.append(item)
            if len(records) >= num_records:
                break
        start += batch_size
    return records


def fetch_wikitext_test(
    num_records: int = 400,
    *,
    min_interval_s: float = 0.25,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    max_retries: int = 4,
) -> list[dict[str, str]]:
    """Fetch general-English passages from Salesforce/wikitext (test split, CC-BY-SA-3.0)."""
    if num_records <= 0:
        raise ValueError("num_records must be positive")

    limiter = RateLimiter(min_interval_s, sleep_fn=sleep_fn, clock_fn=clock_fn)
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    offset = 0
    length = 100

    while len(records) < num_records:
        params = urllib.parse.urlencode(
            {
                "dataset": "Salesforce/wikitext",
                "config": "wikitext-2-raw-v1",
                "split": "test",
                "offset": offset,
                "length": length,
            }
        )
        raw = _http_get(
            f"{WIKITEXT_ROWS_URL}?{params}",
            limiter=limiter,
            urlopen=urlopen,
            sleep_fn=sleep_fn,
            max_retries=max_retries,
        )
        data = json.loads(raw.decode("utf-8"))
        rows = data.get("rows") or []
        if not rows:
            break
        for entry in rows:
            row = entry.get("row") or {}
            text = clean_text(str(row.get("text") or ""))
            # Skip empty lines, WikiText section headings (`= ... =`), and very short fragments.
            if not text or text.startswith("=") or len(text) < 40:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            records.append({"text": text})
            if len(records) >= num_records:
                break
        offset += len(rows)
        if len(rows) < length:
            break
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    """Atomically write records as UTF-8 JSONL with LF line endings."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    items: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


def load_or_fetch_arxiv(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    num_records: int = 12000,
    refresh: bool = False,
    **fetch_kwargs: Any,
) -> tuple[list[dict[str, str]], Path, str]:
    """Load arXiv records from `cache_dir`, fetching and caching them if absent."""
    cache_path = Path(cache_dir) / ARXIV_CACHE_NAME
    if cache_path.is_file() and not refresh:
        cached = read_jsonl(cache_path)
        if len(cached) >= num_records:
            return cached[:num_records], cache_path, file_sha256(cache_path)
    records = fetch_arxiv_records(num_records=num_records, **fetch_kwargs)
    if not records:
        raise RuntimeError("arXiv API returned no records")
    write_jsonl(cache_path, records)
    return records[:num_records], cache_path, file_sha256(cache_path)


def load_or_fetch_general(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    num_records: int = 400,
    refresh: bool = False,
    **fetch_kwargs: Any,
) -> tuple[list[dict[str, str]], Path, str]:
    """Load general-text passages from `cache_dir`, fetching and caching them if absent."""
    cache_path = Path(cache_dir) / GENERAL_CACHE_NAME
    if cache_path.is_file() and not refresh:
        cached = read_jsonl(cache_path)
        if len(cached) >= num_records:
            return cached[:num_records], cache_path, file_sha256(cache_path)
    records = fetch_wikitext_test(num_records=num_records, **fetch_kwargs)
    if not records:
        raise RuntimeError("general-text source returned no records")
    write_jsonl(cache_path, records)
    return records[:num_records], cache_path, file_sha256(cache_path)


def split_records(
    records: Sequence[dict[str, str]],
    *,
    eval_size: int,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically split `records` into `(train_records, eval_records)`."""
    if eval_size <= 0 or eval_size >= len(records):
        raise ValueError(
            f"eval_size ({eval_size}) must be positive and smaller than len(records) "
            f"({len(records)})"
        )
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    eval_records = shuffled[:eval_size]
    train_records = shuffled[eval_size:]
    return train_records, eval_records


def pack_token_blocks(
    token_sequences: Iterable[Sequence[int]],
    eos_token_id: int,
    block_size: int = 128,
) -> list[list[int]]:
    """Concatenate token sequences separated by `eos_token_id` into fixed-size blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    buffer: list[int] = []
    for sequence in token_sequences:
        if not sequence:
            continue
        buffer.extend(int(tok) for tok in sequence)
        buffer.append(int(eos_token_id))
    usable = (len(buffer) // block_size) * block_size
    return [buffer[index : index + block_size] for index in range(0, usable, block_size)]


_SYNTH_TOPICS = (
    ("math.AG", "sheaf cohomology on algebraic varieties", "sheaves and projective bundles"),
    ("math.PR", "concentration inequalities for Markov chains", "ergodic mixing bounds"),
    ("math.CO", "extremal bounds for hypergraph colourings", "combinatorial incidence designs"),
    ("math.NT", "modular forms and L-function zeros", "analytic number theory estimates"),
    ("quant-ph", "entanglement entropy in spin lattices", "unitary circuit decoherence"),
    ("hep-th", "conformal bootstrap bounds in three dimensions", "holographic operator spectra"),
    ("cond-mat.stat-mech", "renormalisation group flow near criticality", "ising lattice scaling"),
    ("gr-qc", "quasinormal modes of perturbed black holes", "asymptotically flat spacetimes"),
)

_SYNTH_METHODS = (
    "spectral decomposition",
    "variational perturbation theory",
    "asymptotic saddle-point analysis",
    "symplectic discretisation",
    "monotone operator splitting",
    "saddle-node bifurcation tracking",
)

_SYNTH_OUTCOMES = (
    "yields sharp upper bounds across all regimes",
    "stabilises numerical convergence under strong coupling",
    "recovers exact scaling exponents in closed form",
    "reduces variance without extra boundary assumptions",
    "establishes global existence for smooth initial data",
    "characterises the transition threshold up to logarithmic factors",
)


def generate_synthetic_arxiv(num_records: int = 360, seed: int = 0) -> list[dict[str, str]]:
    """Generate unique synthetic math and physics (id, title, abstract, primary_category) items."""
    if num_records <= 0:
        raise ValueError("num_records must be positive")
    rng = random.Random(seed)
    records: list[dict[str, str]] = []
    for index in range(num_records):
        category, topic, detail = _SYNTH_TOPICS[index % len(_SYNTH_TOPICS)]
        method = _SYNTH_METHODS[(index // len(_SYNTH_TOPICS)) % len(_SYNTH_METHODS)]
        outcome = _SYNTH_OUTCOMES[(index // 3) % len(_SYNTH_OUTCOMES)]
        alpha = rng.randint(2, 97)
        beta = rng.randint(10, 999)
        title = f"Note {index:04d} on {topic} with parameter alpha={alpha}"
        abstract = (
            f"We study {topic} using {method} for order alpha={alpha} and scale beta={beta}. "
            f"Our formulation relates {detail} to an operator identity on compact domains. "
            f"Under standard regularity hypotheses, the resulting estimate {outcome} in regime "
            f"case {index:04d}."
        )
        records.append(
            {
                "id": f"synthetic/{index:04d}",
                "title": title,
                "abstract": abstract,
                "primary_category": category,
            }
        )
    return records


_GENERAL_SUBJECTS = (
    "harbour",
    "observatory",
    "railway",
    "botanical garden",
    "municipal library",
    "lighthouse",
    "clocktower",
    "bridge",
)

_GENERAL_EVENTS = (
    "opened a public reading room after two winters of restoration work",
    "recorded steady coastal winds throughout the late autumn equinox",
    "expanded its evening schedule for local commuters and visiting students",
    "hosted an annual exhibition of regional maps and archival photographs",
)


def generate_synthetic_general(num_records: int = 80, seed: int = 0) -> list[dict[str, str]]:
    """Generate synthetic general-English prose passages for offline `--tiny` evaluation."""
    if num_records <= 0:
        raise ValueError("num_records must be positive")
    rng = random.Random(seed)
    records: list[dict[str, str]] = []
    for index in range(num_records):
        subject = _GENERAL_SUBJECTS[index % len(_GENERAL_SUBJECTS)]
        event = _GENERAL_EVENTS[(index // len(_GENERAL_SUBJECTS)) % len(_GENERAL_EVENTS)]
        year = 1920 + (index % 95)
        visitors = rng.randint(120, 980)
        text = (
            f"In {year}, the northern {subject} {event}. According to seasonal ledgers, "
            f"roughly {visitors} visitors arrived during week {index + 1} to inspect the "
            f"courtyard and surrounding promenade before dusk."
        )
        records.append({"text": text})
    return records
