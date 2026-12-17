"""SDK depth bounds and the distinction between deep JSON and an interrupted write."""

from __future__ import annotations

import builtins
import dataclasses
import io
import json
from collections import UserDict

import pytest
from crafted_support import small_parser_stack

import training_tracker as tt
from training_tracker import _util
from training_tracker.launcher import cli
from training_tracker.sdk import config as sdk_config
from training_tracker.sdk import run as sdk_run
from training_tracker.sdk.config import Config
from training_tracker.store import RunReader, registry, validate_run_dir

MARKER = "[nested too deeply]"


def nested(depth, factory=dict):
    value = 7
    for _ in range(depth):
        value = {"branch": value} if factory is dict else factory([value])
    return value


def leaf(value):
    depth = 0
    while isinstance(value, (dict, list, tuple)):
        depth += 1
        value = value["branch"] if isinstance(value, dict) else value[0]
    return depth, value


@pytest.fixture
def sdk(store, monkeypatch):
    monkeypatch.setattr(sdk_run.Run, "_start", lambda self: None)
    monkeypatch.setattr(
        sdk_run.prov,
        "capture",
        lambda **kwargs: (
            {"settings": {}, "code": {}, "command": {}, "environment": {}, "hardware": {}},
            None,
        ),
    )
    monkeypatch.setattr(sdk_run.prov, "environment_info", lambda: {"fingerprint": "invented"})


@pytest.mark.parametrize("depth", [101, 2000])
@pytest.mark.parametrize("source", ["dict", "dataclass", "Config", "Mapping"])
def test_init_clips_config_and_same_config_resumes_without_change(
    sdk, monkeypatch, capsys, depth, source
):
    tree = nested(depth)
    config = {"lr": 0.1, "tree": tree}
    if source == "dataclass":
        config = dataclasses.make_dataclass("Defaults", [("lr", float), ("tree", dict)])(0.1, tree)
    elif source == "Config":
        config = Config(config)
    elif source == "Mapping":
        config = UserDict(config)
    run = tt.init(project="depth", config=config, argv=[])
    run.finish()
    recorded = _util.read_json(run.paths.config_json)
    assert isinstance(recorded, dict)
    assert recorded["lr"] == 0.1
    assert leaf(recorded["tree"]) == (63, MARKER)
    assert leaf(tree) == (depth, 7)
    assert validate_run_dir(run.dir) == []
    assert cli.main(["validate", run.id]) == 0
    assert "valid" in capsys.readouterr().out
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(project="depth", config=config, argv=[])
    resumed.finish()
    assert not any(e["type"] == "config_changed_on_resume" for e in RunReader(run.dir).events())


@pytest.mark.parametrize("stored", [None, "not json", "[]", "null", "[" * 101 + "]" * 101])
def test_resume_compares_only_a_readable_config_object(sdk, monkeypatch, stored):
    run = tt.init(config={"lr": 0.1}, argv=[])
    run.finish()
    if stored is None:
        run.paths.config_json.unlink()
    else:
        run.paths.config_json.write_text(stored, encoding="utf-8", newline="\n")
    monkeypatch.setenv("TT_RESUME_FROM", run.id)
    resumed = tt.init(config={"lr": 0.1}, argv=[])
    resumed.finish()
    assert not any(e["type"] == "config_changed_on_resume" for e in RunReader(run.dir).events())


@pytest.mark.parametrize("depth", [101, 2000])
def test_event_and_provenance_values_are_readable_and_warn_once(sdk, capsys, depth):
    run = tt.init(config={"tree": nested(depth)}, argv=[])
    run.event("details", tree=nested(depth))
    run.event("details", tree=nested(depth, tuple))
    run.data_selection("train", "subset", 1, 10, tree=nested(depth))
    run.register_backend({"backend": "cpu", "tree": nested(depth)})
    run.finish()
    events = [e for e in RunReader(run.dir).events() if e["type"] == "details"]
    assert len(events) == 2
    assert all(leaf(e["tree"]) == (64, MARKER) for e in events)
    provenance = _util.read_json(run.paths.provenance_json)
    assert leaf(provenance["data_selection"]["train"]["tree"])[1] == MARKER
    assert leaf(provenance["backend"]["tree"])[1] == MARKER
    assert capsys.readouterr().err.count("[nested too deeply]") == 1


@pytest.mark.parametrize("source", ["file", "override"])
def test_config_sources_and_later_overrides_are_bounded(sdk, tmp_path, source):
    raw = '{"branch":' * 101 + "7" + "}" * 101
    if source == "file":
        path = tmp_path / "defaults.json"
        path.write_text('{"tree":' + raw + "}", encoding="utf-8", newline="\n")
        argv = ["--config", str(path)]
    else:
        argv = ["tree=" + raw, "other=" + raw]
    run = tt.init(config={"tree": {"original": True}}, argv=argv)
    run.finish()
    assert leaf(_util.read_json(run.paths.config_json)["tree"])[1] == MARKER
    assert isinstance(_util.read_json(run.paths.provenance_json), dict)
    assert validate_run_dir(run.dir) == []


def test_nested_dataclass_is_clipped_before_recursive_conversion(sdk):
    @dataclasses.dataclass(frozen=True)
    class Inner:
        tree: dict

    @dataclasses.dataclass(frozen=True)
    class Outer:
        inner: Inner

    run = tt.init(config=Outer(Inner(nested(2000))), argv=[])
    run.finish()
    assert leaf(_util.read_json(run.paths.config_json)["inner"]["tree"]) == (62, MARKER)
    assert validate_run_dir(run.dir) == []


@pytest.mark.parametrize("source", ["dict", "Config", "Mapping", "dataclass"])
def test_valid_configs_keep_their_original_json_representation(sdk, capsys, source):
    @dataclasses.dataclass
    class Inner:
        value: int = 3

    @dataclasses.dataclass
    class Defaults:
        items: list
        pair: tuple
        sub: dict

    if source == "dataclass":
        config = Defaults([Inner()], (Inner(),), {"inner": Inner()})
        expected = {"items": [{"value": 3}], "pair": [{"value": 3}], "sub": {"inner": {"value": 3}}}
    else:
        config = {"model.name": "resnet", "sub": UserDict({"a.b": 1}), "box": Inner()}
        expected = {"model.name": "resnet", "sub": {"a.b": 1}, "box": str(config["box"])}
        if source == "Config":
            config = Config(config)
        elif source == "Mapping":
            config = UserDict(config)
    run = tt.init(config=config, argv=[])
    run.finish()
    assert _util.read_json(run.paths.config_json) == expected
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("source", ["dict", "Config", "UserDict"])
def test_deep_dataclass_inside_mapping_config_stays_an_object(sdk, capsys, source):
    @dataclasses.dataclass
    class Box:
        data: dict

    box = Box(nested(63))
    config = {"box": box}
    if source == "Config":
        config = Config(config)
    elif source == "UserDict":
        config = UserDict(config)
    run = tt.init(config=config, argv=[])
    run.finish()
    assert _util.read_json(run.paths.config_json) == {"box": str(box)}
    assert isinstance(run.config["box"], Box)
    assert run.config["box"] == box
    assert capsys.readouterr().err == ""


def test_clipping_sibling_value_keeps_dataclass_as_text(sdk, capsys):
    @dataclasses.dataclass
    class Box:
        data: dict

    box = Box({"x": 1})
    run = tt.init(config={"box": box, "tree": nested(70)}, argv=[])
    run.finish()
    recorded = _util.read_json(run.paths.config_json)
    assert recorded["box"] == str(box)
    assert leaf(recorded["tree"]) == (63, MARKER)
    assert isinstance(run.config["box"], Box)
    assert run.config["box"] == box
    assert capsys.readouterr().err.count("[nested too deeply]") == 1


@pytest.mark.parametrize("depth", [101, 2000])
def test_nested_mapping_inside_dict_config_is_clipped(sdk, capsys, depth):
    tree = nested(depth)
    run = tt.init(config={"sub": UserDict(tree)}, argv=[])
    run.finish()
    recorded = _util.read_json(run.paths.config_json)
    assert isinstance(recorded, dict)
    assert leaf(recorded["sub"]) == (63, MARKER)
    assert leaf(tree) == (depth, 7)
    assert validate_run_dir(run.dir) == []
    assert capsys.readouterr().err.count("[nested too deeply]") == 1


def test_event_records_config_with_dotted_key_as_text(sdk, capsys):
    run = tt.init(config={"model.name": "resnet"}, argv=[])
    run.event("snapshot", cfg=run.config)
    run.finish()
    event = next(e for e in RunReader(run.dir).events() if e["type"] == "snapshot")
    assert event["cfg"] == str(run.config)
    assert capsys.readouterr().err == ""


def test_nested_config_keeps_the_existing_copy_error(sdk):
    with pytest.raises(AttributeError, match="config is frozen"):
        tt.init(config={"sub": Config({"a.b": 1})}, argv=[])


@pytest.mark.parametrize("unset", [False, True])
def test_event_records_dataclass_as_text_without_warning(sdk, capsys, unset):
    @dataclasses.dataclass
    class Box:
        data: dict
        missing: int = dataclasses.field(init=False, repr=False)

    box = Box(nested(64))
    if not unset:
        box.missing = 1
    run = tt.init(argv=[])
    run.event("box", box=box)
    run.finish()
    event = next(e for e in RunReader(run.dir).events() if e["type"] == "box")
    assert event["box"] == str(box)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("source", ["override", "data_selection"])
def test_override_and_data_selection_preserve_63_level_values(sdk, capsys, source):
    tree = nested(63)
    argv = ["tree=" + json.dumps(tree)] if source == "override" else []
    run = tt.init(config={"tree": tree}, argv=argv)
    if source == "data_selection":
        run.data_selection("train", "subset", 1, 10, tree=tree)
    run.finish()
    assert _util.read_json(run.paths.config_json)["tree"] == tree
    provenance = _util.read_json(run.paths.provenance_json)
    if source == "override":
        assert provenance["config_sources"]["overrides"]["tree"] == tree
    else:
        assert provenance["data_selection"]["train"]["tree"] == tree
    assert capsys.readouterr().err == ""


def test_scalar_and_timing_paths_do_not_clip(sdk, monkeypatch):
    run = tt.init(argv=[])

    def unexpected(*args, **kwargs):
        pytest.fail("per-step logging must not walk values")

    with monkeypatch.context() as patch:
        patch.setattr(_util, "clip_depth", unexpected)
        patch.setattr(sdk_config, "clip_depth", unexpected)
        patch.setattr(sdk_config, "record_value", unexpected)
        patch.setattr(sdk_run, "record_value", unexpected)
        patch.setattr(run, "_record_value", unexpected)
        for name in ("clip_depth", "record_value"):
            if hasattr(registry, name):
                patch.setattr(registry, name, unexpected)
        run.log({"loss": 0.5})
        run._record_timing({"step": 0, "t": 1, "total": 0.1})
        run.flush()
    run.finish()
    assert RunReader(run.dir).series()["loss"][0][2] == 0.5
    assert _util.read_jsonl(run.paths.timing)[0]["total"] == 0.1


def test_artifact_and_lineage_metadata_are_bounded(sdk, tmp_path, capsys):
    parent = tt.init(argv=[])
    parent.finish()
    run = tt.init(argv=[])
    path = tmp_path / "data.bin"
    path.write_bytes(b"invented")
    assert run.log_artifact(path, kind=nested(101)) is not None
    run.use_run(parent.id, role=nested(101))
    run.finish()
    assert leaf(_util.read_jsonl(run.paths.artifact_manifest)[0]["kind"])[1] == MARKER
    assert leaf(_util.read_jsonl(run.paths.lineage)[0]["role"])[1] == MARKER
    assert capsys.readouterr().err.count("[nested too deeply]") == 1


def test_promoted_model_keeps_bounded_config_and_clips_note(sdk, capsys):
    run = tt.init(config={"tree": nested(101)}, argv=[])
    run.checkpoints.save({}, step=0, saver=lambda state, path: path.write_bytes(b"weights"))
    run.finish()
    capsys.readouterr()
    registry.promote(RunReader(run.dir), "depth", note=nested(2000))
    model = registry.get_model("depth")
    assert model["lineage"]["config"] == _util.read_json(run.paths.config_json)
    assert leaf(model["note"]) == (99, MARKER)
    assert capsys.readouterr().err.count("[nested too deeply]") == 1


def test_promoted_model_preserves_legacy_70_level_config(sdk, capsys):
    run = tt.init(argv=[])
    run.checkpoints.save({}, step=0, saver=lambda state, path: path.write_bytes(b"weights"))
    run.finish()
    config = nested(70)
    _util.atomic_write_json(run.paths.config_json, config)
    registry.promote(RunReader(run.dir), "legacy")
    assert registry.get_model("legacy")["lineage"]["config"] == config
    assert capsys.readouterr().err == ""


def test_promoted_model_bounds_the_whole_imported_record(sdk, capsys):
    run = tt.init(argv=[])
    run.checkpoints.save({}, step=0, saver=lambda state, path: path.write_bytes(b"weights"))
    run.finish()
    _util.atomic_write_json(run.paths.config_json, nested(99))
    registry.promote(RunReader(run.dir), "imported")
    model = registry.get_model("imported")
    assert leaf(model["lineage"]["config"]) == (98, MARKER)
    assert capsys.readouterr().err.count("[nested too deeply]") == 1


@pytest.mark.parametrize("factory", [dict, list, tuple])
def test_iterative_clip_preserves_original_and_exact_boundary(factory):
    for depth in (0, 1, 64):
        value = nested(depth, factory)
        assert _util.clip_depth(value, 64) is value
    value = nested(2000, factory)
    result = _util.clip_depth(value, 64)
    assert leaf(result) == (64, MARKER)
    assert leaf(value) == (2000, 7)
    assert _util.clip_depth(value, 0) == MARKER


def test_clip_handles_shared_and_cyclic_containers_without_mutating_them():
    shared = {"branch": [1, 2]}
    value = {"a": shared, "b": shared}
    assert _util.clip_depth(value, 3) is value
    cycle = []
    cycle.append(cycle)
    assert leaf(_util.clip_depth(cycle, 64)) == (64, MARKER)
    assert cycle[0] is cycle


def test_clip_only_expands_dataclasses_when_requested():
    @dataclasses.dataclass
    class Box:
        data: dict
        missing: int = dataclasses.field(init=False, repr=False)

    box = Box(nested(101))
    config = Config({"a.b": 1})
    assert _util.clip_depth(config, 64) is config
    assert _util.clip_depth(box, 64) is box
    assert _util.clip_depth(box, 64, include_dataclasses=True) is box
    box.missing = 1
    clipped = _util.clip_depth(box, 64, include_dataclasses=True)
    assert leaf(clipped["data"]) == (63, MARKER)
    assert leaf(box.data) == (101, 7)


def test_loads_does_not_walk_scalar_leaves(monkeypatch):
    scalar_visits = []

    def track(value, types):
        if types is dict and builtins.isinstance(value, float):
            scalar_visits.append(value)
        return builtins.isinstance(value, types)

    raw = json.dumps({"embedding": [[0.5] * 50 for _ in range(200)]})
    monkeypatch.setattr(_util, "isinstance", track, raising=False)
    assert _util.loads(raw) == json.loads(raw)
    assert scalar_visits == []


@pytest.mark.parametrize("factory", [dict, list])
def test_loads_still_enforces_container_depth(factory):
    assert _util.loads(json.dumps(nested(100, factory))) == nested(100, factory)
    value = [nested(99, factory), nested(99, factory)]
    assert _util.loads(json.dumps(value)) == value
    with pytest.raises(ValueError):
        _util.loads(json.dumps(nested(101, factory)))
    with pytest.raises(ValueError):
        _util.loads(json.dumps([nested(100, factory), nested(100, factory)]))


def test_deep_complete_scalar_line_is_not_an_unreadable_tail(sdk, capsys):
    run = tt.init(argv=[])
    run.finish()
    raw = '{"step":0,"t":1,"m":{"loss":0.5,"tree":' + "[" * 150 + "0" + "]" * 150 + "}}\n"
    run.paths.scalars.write_text(raw, encoding="utf-8", newline="\n")
    assert _util.unreadable_jsonl_tail(run.paths.scalars) == 0
    assert RunReader(run.dir).series()["loss"] == [(0, 1.0, 0.5)]
    assert cli.main(["verify", run.id]) == 0
    assert cli.main(["validate", run.id]) == 1
    assert "nested more than 100 levels deep" in capsys.readouterr().out


@pytest.mark.parametrize("tail", [b"", b'{"partial":', b"garbage\n", b"\xff\n"])
@pytest.mark.parametrize("prefix", [b"", b"{}\n", b"bad\n" * 3000])
def test_long_complete_last_line_and_partial_suffix(tmp_path, tail, prefix):
    path = tmp_path / "events.jsonl"
    line = json.dumps({"text": "x" * 19988}).encode() + b"\n"
    assert len(line) == 20001
    path.write_bytes(prefix + line + tail)
    assert _util.unreadable_jsonl_tail(path) == len(tail)


def test_tail_reads_each_byte_once_even_after_many_bad_lines(tmp_path, monkeypatch):
    data = b"{}\n" + b"garbage\n" * 40000 + b"partial"
    reads = []

    class File(io.BytesIO):
        def read(self, size=-1):
            block = super().read(size)
            reads.append(len(block))
            return block

    monkeypatch.setattr(_util, "open", lambda *args: File(data), raising=False)
    assert _util.unreadable_jsonl_tail(tmp_path / "events.jsonl") == len(data) - 3
    assert sum(reads) == len(data)
    assert max(reads) <= 8192


@pytest.mark.parametrize(
    "data",
    [b"", b"{}", b"garbage\n" * 5000, b"[" * 100000 + b"]" * 100000 + b"\n"],
    ids=["empty", "incomplete", "garbage", "parser-depth"],
)
def test_tail_without_a_complete_parseable_line_counts_entire_file(tmp_path, monkeypatch, data):
    small_parser_stack(monkeypatch)
    path = tmp_path / "events.jsonl"
    path.write_bytes(data)
    assert _util.unreadable_jsonl_tail(path) == len(data)
    assert _util.unreadable_jsonl_tail(tmp_path / "missing") == 0
