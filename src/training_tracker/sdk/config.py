"""Run configuration: defaults, a config file, then `key=value` overrides.

The style follows Hydra's command-line overrides without the dependency.
See ARCHITECTURE.md §7.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .._util import MAX_SDK_DEPTH, clip_depth, warn

# `lr=3e-4`, `optim.lr=3e-4`. Keys are dotted identifiers.
_OVERRIDE = re.compile(r"^([A-Za-z_][\w\-]*(?:\.[A-Za-z_][\w\-]*)*)=(.*)$", re.DOTALL)

REDACTED = "<redacted>"

# --- what counts as a credential -------------------------------------------
#
# A value is never written to disk when the name it is stored under looks like
# a credential, or when the value itself has the shape of one. The same test
# decides what `redact()` hides in config.json and what `redact_argv()` hides
# in a recorded command line, so the two records cannot disagree.

# A name is judged word by word, so `hfToken`, `HF_TOKEN` and `hf-token` are
# alike, and `monkey` or `tokenizer` is one word that names nothing secret.
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")

# A name holding one of these words is a credential whatever else it says.
_SECRET_WORDS = frozenset(
    "secrets passwords pwd cred creds credentials apikeys accesskey accesskeys privatekey "
    "privatekeys auth authorization authentication oauth bearer cookie cookies jwt dsn pat "
    "signature signatures connectionstring connstr".split()
)
# So is a name holding a word that ends in one of these: `dbpassword`, `clientsecret`.
_SECRET_ENDINGS = ("password", "passwd", "passphrase", "secret", "credential", "apikey")
# These words name a credential too, except beside a word that makes the name
# a measurement: `max_tokens` and `session_length` are ordinary settings.
_AMBIGUOUS_WORDS = frozenset({"session", "sessions"})
_TOKEN_WORDS = frozenset({"tokens"})
_TOKEN_ENDING = "token"
_MEASURE_WORDS = frozenset(
    "max min num n count total len length size limit budget per dim timeout ttl".split()
)
# A tokenizer's vocabulary and a model's hyperparameters are named with the same
# word as a credential (`pad_token`, `pad_token_id`, `token_dropout`), so a
# token word counts as a credential only when the words around it still fit one.
_TOKEN_VOCAB_WORDS = frozenset("pad mask eos bos cls sep unk special".split())
_TOKEN_VALUE_WORDS = frozenset("value val string str text file path".split())
# Beside one of these the plural `tokens` is a set of credentials (`api_tokens`), never a count.
_TOKEN_OWNER_WORDS = frozenset(
    "api access auth oauth bearer refresh id private secret session hub user client".split()
)
# `api_key`, `access_key`, `private_key`: a credential however short its value.
_KEY_QUALIFIERS = frozenset({"api", "access", "private"})
# Any other name that ends in the word `key` (`wandb_key`, `key`) is a
# credential only when its value is a string at least this long. `sort_key =
# "name"` stays readable; an API key is longer than that.
_MIN_KEY_CHARS = 16

# `_SECRET_UNLESS_COUNT`: a name that is a credential only through the plural `tokens`
# (`batch_tokens`, `prompt_tokens`). Its value is hidden unless it is a number: 3072 is how
# many, and a real hyperparameter went unrecorded when it was hidden (2026-11-19).
_NOT_SECRET, _SECRET_IF_LONG, _SECRET_UNLESS_COUNT, _SECRET = 0, 1, 2, 3

# Values that are credentials whatever they are called: a URL that carries a
# password, a private key block, and the token formats of common providers.
_SECRET_VALUE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9+.\-]*://[^\s/:@]+:[^\s/@]+@"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\bsk-[A-Za-z0-9_\-]{32,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}"
    r"|\bhf_[A-Za-z0-9]{30,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bxox[abprs]-[A-Za-z0-9\-]{10,}"
)


def _token_credential(words: list[str]) -> int:
    """The strength a token word gives a name: none, a secret, or a secret unless a count."""
    found = _NOT_SECRET
    for index, word in enumerate(words):
        if word not in _TOKEN_WORDS and not word.endswith(_TOKEN_ENDING):
            continue
        if index > 0 and words[index - 1] in _TOKEN_VOCAB_WORDS:
            continue
        if all(after in _TOKEN_VALUE_WORDS for after in words[index + 1 :]):
            # `api_tokens` names credentials whatever its value; `batch_tokens` names a count.
            count = word in _TOKEN_WORDS and not _TOKEN_OWNER_WORDS.intersection(words)
            found = max(found, _SECRET_UNLESS_COUNT if count else _SECRET)
    return found


def _segment_strength(words: list[str]) -> int:
    if any(word in _SECRET_WORDS or word.endswith(_SECRET_ENDINGS) for word in words):
        return _SECRET
    for first, second in zip(words, words[1:], strict=False):
        if first in _KEY_QUALIFIERS and second in ("key", "keys"):
            return _SECRET
        if first in ("connection", "conn") and second in ("string", "str"):
            return _SECRET
    if not _MEASURE_WORDS.intersection(words):
        if any(word in _AMBIGUOUS_WORDS for word in words):
            return _SECRET
        token = _token_credential(words)
        if token:
            return token
    if words and words[-1] == "key":
        return _SECRET_IF_LONG
    return _NOT_SECRET


def _name_strength(name: str) -> int:
    """How strongly a name suggests a credential. Each dotted segment counts on its own."""
    return max(
        (_segment_strength([w.lower() for w in _WORD.findall(part)]) for part in name.split(".")),
        default=_NOT_SECRET,
    )


def _is_count(value: Any) -> bool:
    """True for a number, and for text that is one (a command line's `batch_tokens=3072`)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            return False
        return True
    return False


def _is_secret(strength: int, value: Any) -> bool:
    """True if `value`, stored under a name of this strength, must not be written down."""
    # Judged by type, never by comparing: a config may hold an array, and an
    # array compared with a constant has no single truth value.
    if value is None or (isinstance(value, (str, bool, int, float)) and not value):
        return False  # nothing to hide, and the reader learns that the value was unset
    if strength == _SECRET:
        return True
    if strength == _SECRET_UNLESS_COUNT:
        return not _is_count(value)
    if isinstance(value, str):
        if strength == _SECRET_IF_LONG and len(value) >= _MIN_KEY_CHARS:
            return True
        return bool(_SECRET_VALUE.search(value))
    return False


def parse_value(text: str) -> Any:
    """Turn the right-hand side of an override into a Python value.

    JSON is tried first, so numbers, booleans, null, lists and quoted strings
    behave as written. Python spellings of the constants are accepted too.
    Anything else is a plain string.
    """
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    constants = {"True": True, "False": False, "None": None}
    if stripped in constants:
        return constants[stripped]
    return text


def split_argv(argv: list[str]) -> tuple[list[tuple[str, Any]], str | None]:
    """Pick `key=value` overrides and `--config PATH` out of an argument list."""
    overrides: list[tuple[str, Any]] = []
    config_file: str | None = None
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == "--config" and index + 1 < len(argv):
            config_file = argv[index + 1]
            index += 2
            continue
        if arg.startswith("--config="):
            config_file = arg.split("=", 1)[1]
        elif not arg.startswith("-"):
            match = _OVERRIDE.match(arg)
            if match:
                overrides.append((match.group(1), parse_value(match.group(2))))
        index += 1
    return overrides, config_file


def load_config_file(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".toml":
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"config file must be .toml or .json, not {path.suffix!r}")


def record_value(
    value: Any,
    warned: set[str],
    *,
    include_dataclasses: bool = False,
    include_mappings: bool = False,
) -> Any:
    """Bound user values before recursive copying, redaction or recording."""
    clipped = clip_depth(
        value,
        MAX_SDK_DEPTH,
        include_dataclasses=include_dataclasses,
        include_mappings=include_mappings,
    )
    if clipped is not value and "depth" not in warned:
        warned.add("depth")
        warn(f"values nested more than {MAX_SDK_DEPTH} levels deep replaced by [nested too deeply]")
    return clipped


def _to_dict(defaults: Any, warned: set[str]) -> dict[str, Any]:
    if defaults is None:
        return {}
    if isinstance(defaults, Config):
        return _to_dict(defaults._data, warned)
    if dataclasses.is_dataclass(defaults) and not isinstance(defaults, type):
        defaults = record_value(defaults, warned, include_dataclasses=True, include_mappings=True)
        if dataclasses.is_dataclass(defaults):
            return dataclasses.asdict(defaults)
    if isinstance(defaults, Mapping):
        return copy.deepcopy(record_value(dict(defaults), warned, include_mappings=True))
    raise TypeError("config must be a dict, a dataclass instance, or None")


def _merge(base: dict[str, Any], extra: Mapping[str, Any]) -> None:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _set_dotted(target: dict[str, Any], dotted: str, value: Any) -> bool:
    """Set a dotted key. Returns False if the key did not exist before."""
    parts = dotted.split(".")
    node = target
    existed = True
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
            existed = False
        node = node[part]
    existed = existed and parts[-1] in node
    node[parts[-1]] = value
    return existed


def resolve_config(
    defaults: Any = None, argv: list[str] | None = None, *, warned: set[str] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve the configuration. Later sources win.

    1. `defaults`: a dict or dataclass instance.
    2. The file named by `--config`.
    3. `key=value` overrides.

    Returns the resolved dict and a record of where values came from.
    """
    warned = warned if warned is not None else set()
    resolved = _to_dict(defaults, warned)
    overrides, config_file = split_argv(argv or [])
    sources: dict[str, Any] = {"config_file": None, "overrides": {}, "unknown_keys": []}
    if config_file:
        _merge(resolved, record_value(load_config_file(config_file), warned, include_mappings=True))
        sources["config_file"] = str(config_file)
    for key, value in overrides:
        value = record_value(value, warned, include_mappings=True)
        if not _set_dotted(resolved, key, value):
            sources["unknown_keys"].append(key)
        sources["overrides"][key] = value
    return record_value(resolved, warned, include_mappings=True), sources


def redact(data: Any, _key: str = "", _inherited: int = _NOT_SECRET) -> Any:
    """Copy of `data` with credential-looking values replaced by `<redacted>`.

    A value is replaced when the key it is stored under looks like a
    credential (`api_key`, `hf_token`, `password`, ...), when the value has the
    shape of one (a URL with a password in it, a provider's token format), and
    when it sits anywhere inside a table whose own name looks like a
    credential: every value under `[secrets]` or `[auth]` is replaced, whatever
    its key. Keys may be dotted, as in the record of `key=value` overrides.

    Unset values (`None`, `""`, `False`, `0`) are left as they are.
    """
    strength = max(_inherited, _name_strength(_key) if _key else _NOT_SECRET)
    if isinstance(data, Mapping):
        return {k: redact(v, str(k), strength) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [redact(v, "", strength) for v in data]
    return REDACTED if _is_secret(strength, data) else data


def redact_argv(argv: list[str]) -> list[str]:
    """Copy of a command line with credential values replaced by `<redacted>`.

    A command line is recorded in several places, and a credential passed on
    it would otherwise be readable in each of them. Replaced, by the same test
    `redact()` applies to config values:

    - the value in `api_key=VALUE`, when any dotted part of the name looks like
      a credential;
    - the value in `--token=VALUE`;
    - the argument after `--token`, unless that argument starts with `-`;
    - any argument, or the value of any `name=VALUE`, that has the shape of a
      credential whatever it is called.

    The result is for records and display. It cannot be run again, which is
    why `tt resume` refuses a command that contains `<redacted>`. Pass
    credentials to a training script through environment variables instead.
    """
    cleaned: list[str] = []
    flag = _NOT_SECRET  # strength of a credential-looking option still waiting for its value
    for arg in argv:
        waiting, flag = flag, _NOT_SECRET
        if not isinstance(arg, str):
            cleaned.append(arg)
            continue
        name, equals, value = arg.partition("=")
        option = arg.startswith("-")
        if waiting and not option and _is_secret(waiting, arg):
            arg = REDACTED
        elif equals and _is_secret(_name_strength(name.lstrip("-")), value):
            arg = f"{name}={REDACTED}"
        elif _SECRET_VALUE.search(arg):
            arg = REDACTED
        elif option and not equals:
            flag = _name_strength(arg.lstrip("-"))
        cleaned.append(arg)
    return cleaned


def redacted_values(argv: list[str]) -> list[str]:
    """The credential values that `redact_argv` replaces in this command line.

    For the launcher, which also keeps them out of the output it captures.
    """
    values = []
    for real, shown in zip(argv, redact_argv(argv), strict=True):
        if isinstance(real, str) and real != shown:
            # Either the whole argument was replaced, or everything after `name=`.
            values.append(real if shown == REDACTED else real[len(shown) - len(REDACTED) :])
    return values


def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """`{"optim": {"lr": 1}}` becomes `{"optim.lr": 1}`."""
    out: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


class Config(Mapping):
    """Frozen configuration with attribute and item access.

    `cfg.lr`, `cfg["lr"]`, `cfg.optim.lr`, and `cfg.get("lr", 0.1)` all work.
    Assignment raises, so the config written to disk stays true for the run.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        object.__setattr__(self, "_data", dict(data or {}))

    def _wrap(self, value: Any) -> Any:
        return Config(value) if isinstance(value, dict) else value

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return self._wrap(self._data[name])
        except KeyError:
            raise AttributeError(f"config has no key {name!r}") from None

    def __getitem__(self, key: str) -> Any:
        node: Any = self._data
        for part in str(key).split("."):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(key)
            node = node[part]
        return self._wrap(node)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("config is frozen; pass overrides at launch instead")

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data!r})"

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)
