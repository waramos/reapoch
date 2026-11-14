"""Settings used by the SDK and launcher, including capture boundaries."""

import io
import json
from pathlib import Path

import pytest

import training_tracker as tt
import training_tracker.sdk.run as run_module
from training_tracker import settings
from training_tracker._util import read_json
from training_tracker.launcher import cli, envspec, supervisor
from training_tracker.paths import ensure_store, load_machine_config, tt_home
from training_tracker.probes import provenance
from training_tracker.sdk.datasets import resolve_alias


def test_store_uses_settings_and_environment_fast_path(monkeypatch, tmp_path):
    monkeypatch.delenv("TT_HOME", raising=False)
    settings.global_config_path().write_text('store = "runs-here"\n', encoding="utf-8")
    assert tt_home() == settings.config_dir() / "runs-here"
    monkeypatch.setenv("TT_HOME", str(tmp_path / "explicit"))
    monkeypatch.setattr(settings, "load", lambda: (_ for _ in ()).throw(AssertionError()))
    assert tt_home() == tmp_path / "explicit"


def test_machine_paths_resolve_from_settings_file_and_ignore_legacy(store):
    (store / "config.toml").write_text('[datasets]\nlegacy = "ignored"\n', encoding="utf-8")
    settings.global_config_path().write_text(
        '[datasets]\ntoy = "data"\n[backends.environments]\ncpu = {python = "python"}\n',
        encoding="utf-8",
    )
    assert "legacy" not in load_machine_config()["datasets"]
    assert resolve_alias("toy") == settings.config_dir() / "data"
    assert Path(envspec.for_backend("cpu").path) == settings.config_dir() / "python"
    assert envspec.configured_backends()["cpu"] == envspec.for_backend("cpu")


def test_store_protects_itself_from_git(tmp_path):
    root = ensure_store(tmp_path / ".tt")
    assert (root / ".gitignore").read_text(encoding="utf-8") == "*\n"
    assert ensure_store(root) == root


def test_missing_alias_explains_settings_command():
    import pytest

    with pytest.raises(KeyError, match="tt config set datasets.NAME PATH"):
        resolve_alias("missing")


@pytest.fixture
def capture_stubs(monkeypatch):
    """Distinct markers expose accidental copies anywhere in a run directory."""
    monkeypatch.setattr(
        provenance,
        "git_info",
        lambda cwd=None: ({"root": "D:/private-root", "available": True}, "PATCH_MARKER"),
    )
    monkeypatch.setattr(
        provenance,
        "environment_info",
        lambda: {
            "packages": ["PRIVATE_PACKAGE_MARKER==1"],
            "freeze_sha256": "hash",
            "fingerprint": "fingerprint",
            "name": "example",
            "kind": "python",
        },
    )
    monkeypatch.setattr(
        provenance,
        "local_info",
        lambda root=None: {
            "host": "HOST_MARKER",
            "user": "USER_MARKER",
            "cwd": "D:/private-root",
            "env": {"TT_LOCAL": "LOCAL_ENV_MARKER"},
        },
    )
    monkeypatch.setattr(provenance, "allowed_env", lambda: {"TT_FLAG": "ENV_MARKER"})
    monkeypatch.setattr(provenance, "system_info", lambda: {})
    monkeypatch.setattr(provenance.socket, "gethostname", lambda: "HOST_MARKER")
    monkeypatch.setattr(provenance.sys, "argv", ["D:/private-root/train.py"])

    class Sample:
        def __init__(self, emit, **kwargs):
            self.emit = emit
            self.peaks = {}

        def start(self, probes=None):
            self.emit({"TELEMETRY_MARKER": 1})

        def stop(self):
            pass

    monkeypatch.setattr(run_module, "Sampler", Sample)
    monkeypatch.setattr(supervisor, "Sampler", Sample)


def assert_absent(root, markers):
    for path in root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            for marker in markers:
                assert marker.encode() not in content, (path.name, marker)


@pytest.mark.parametrize(
    ("switch", "markers"),
    [
        ("telemetry", ["TELEMETRY_MARKER"]),
        ("step_timing", ["TIMING_MARKER"]),
        ("git_patch", ["PATCH_MARKER"]),
        ("packages", ["PRIVATE_PACKAGE_MARKER"]),
        ("env_vars", ["ENV_MARKER", "LOCAL_ENV_MARKER"]),
        ("host_details", ["HOST_MARKER", "USER_MARKER", "D:/private-root"]),
    ],
)
def test_sdk_capture_off_has_no_copy_anywhere(store, monkeypatch, capture_stubs, switch, markers):
    settings.global_config_path().write_text(f"[capture]\n{switch} = false\n", encoding="utf-8")
    run = tt.init(project="example", argv=[])
    # A backend registration must not restart telemetry in a supervised process.
    run.supervised = True
    run.register_backend({"backend": "cpu"}, memory_stats=lambda: {"TELEMETRY_MARKER": 1})
    for _ in run.timed(range(2)):
        with run.phase("TIMING_MARKER"):
            pass
    run.finish()
    assert_absent(run.dir, markers)
    if switch == "step_timing":
        assert not run.paths.timing.exists()
    if switch == "telemetry":
        assert not run.paths.system.exists()
    recorded = read_json(run.paths.provenance_json)
    if switch == "packages":
        assert recorded["environment"]["freeze_sha256"] == "hash"
        assert recorded["environment"]["fingerprint"] == "fingerprint"
    if switch == "host_details":
        assert "local" not in recorded
        assert "host" not in read_json(run.paths.status_json)


@pytest.mark.parametrize(
    "switch,markers",
    [
        ("stdout", ["OUTPUT_MARKER"]),
        ("telemetry", ["TELEMETRY_MARKER"]),
        ("git_patch", ["PATCH_MARKER"]),
        ("packages", ["PRIVATE_PACKAGE_MARKER"]),
        ("env_vars", ["ENV_MARKER", "LOCAL_ENV_MARKER"]),
        ("host_details", ["HOST_MARKER", "USER_MARKER", "D:/private-root"]),
    ],
)
def test_launcher_capture_off_has_no_copy_anywhere(
    store, monkeypatch, capture_stubs, switch, markers
):
    settings.global_config_path().write_text(f"[capture]\n{switch} = false\n", encoding="utf-8")
    child_env = {}

    class Child:
        pid = 123
        returncode = 1

        def __init__(self, argv, **kwargs):
            child_env.update(kwargs["env"])
            self.stdout = io.BytesIO(b"OUTPUT_MARKER\n")
            self.stderr = io.BytesIO(b"OUTPUT_MARKER\n")

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(supervisor.subprocess, "Popen", Child)
    result = supervisor.launch(
        supervisor.LaunchRequest(["D:/private-root/python", "train.py"], echo=False)
    )
    assert_absent(result.run_dir, markers)
    if switch == "stdout":
        assert not (result.run_dir / "stdout.log").exists()
        assert not (result.run_dir / "stderr.log").exists()
    if switch == "host_details":
        assert "host" not in read_json(result.run_dir / "status.json")
        assert "local" not in read_json(result.run_dir / "provenance.json")
    assert child_env["TT_STRICT_DEVICE"] == "0"


def test_disabled_output_still_echoes_and_redacts():
    echo, tail = io.BytesIO(), []
    supervisor._pump(
        io.BytesIO(b"visible credential-value\n"), None, echo, tail, [b"credential-value"]
    )
    assert echo.getvalue() == b"visible <redacted>\n"
    assert tail == []


def test_settings_defaults_explicit_overrides_and_registration(
    store, monkeypatch, tmp_path, capture_stubs
):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("TT_PROJECT_DIR", str(root))
    (root / "tt.toml").write_text(
        """project = "configured"
[capture]
telemetry_interval = 7.0
timing_every = 11
[checkpoints]
keep_last = 1
best_metric = "accuracy"
mode = "max"
[ui]
accent = "#123456"
""",
        encoding="utf-8",
    )
    run = tt.init(argv=[])
    assert run.meta["project"] == "configured"
    assert run._telemetry_interval == 7
    assert run._timer.every == 11
    assert (run.checkpoints.keep_last, run.checkpoints.best_metric, run.checkpoints.mode) == (
        1,
        "accuracy",
        "max",
    )
    run.checkpoints.configure(keep_last=8, mode="min")
    assert run.checkpoints.keep_last == 8 and run.checkpoints.mode == "min"
    recorded = read_json(run.paths.provenance_json)
    assert recorded["settings"]["layers"] == ["project"]
    assert str(root) not in json.dumps(recorded["settings"])
    assert recorded["local"]["settings_files"]["project"] == str(root / "tt.toml")
    assert read_json(store / "projects" / "configured.json")["ui"] == {"accent": "#123456"}
    run.finish()
    run = tt.init(project="explicit", timing_every=2, telemetry_interval=3, argv=[])
    assert run.meta["project"] == "explicit"
    assert run._timer.every == 2 and run._telemetry_interval == 3
    assert read_json(run.paths.provenance_json)["settings"]["capture"]["timing_every"] == 2
    run.finish()


def test_project_config_between_defaults_and_explicit_file(
    store, monkeypatch, tmp_path, capture_stubs
):
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    (tmp_path / "tt.toml").write_text('[run]\nconfig = "defaults.toml"\n', encoding="utf-8")
    (tmp_path / "defaults.toml").write_text("a = 2\nb = 2\nc = 2\n", encoding="utf-8")
    explicit = tmp_path / "explicit.json"
    explicit.write_text('{"b": 3, "c": 3}', encoding="utf-8")
    run = tt.init(config={"a": 1, "b": 1, "c": 1, "d": 1}, argv=["--config", str(explicit), "c=4"])
    assert run.config.to_dict() == {"a": 2, "b": 3, "c": 4, "d": 1}
    assert read_json(run.paths.provenance_json)["settings"]["run"]["config"] == "defaults.toml"
    run.finish()


@pytest.mark.parametrize("filename,content", [("bad.toml", "not TOML"), ("bad.json", "[]")])
def test_invalid_project_config_warns_without_stopping_run(
    store, monkeypatch, tmp_path, capture_stubs, capsys, filename, content
):
    monkeypatch.setenv("TT_PROJECT_DIR", str(tmp_path))
    (tmp_path / "tt.toml").write_text(f'[run]\nconfig = "{filename}"\n', encoding="utf-8")
    (tmp_path / filename).write_text(content, encoding="utf-8")
    run = tt.init(config={"a": 1}, argv=[])
    assert run.config["a"] == 1
    assert "run.config could not be loaded" in capsys.readouterr().err
    run.finish()


@pytest.mark.parametrize(
    "key,flag", [("require_question", "--question"), ("require_prediction", "--predict")]
)
def test_required_intent_checked_before_launch(monkeypatch, key, flag):
    settings.global_config_path().write_text(f"[run]\n{key} = true\n", encoding="utf-8")
    monkeypatch.setattr(cli, "launch", lambda request: pytest.fail("must not launch"))
    with pytest.raises(SystemExit, match=flag):
        cli.main(["run", "--", "python", "train.py"])


@pytest.mark.parametrize("command", [["queue", "add"], ["sweep", "--grid", "lr=0.1,0.2"]])
@pytest.mark.parametrize(
    "key,flag", [("require_question", "--question"), ("require_prediction", "--predict")]
)
@pytest.mark.parametrize("blank", [[], [" "]])
def test_queued_intent_requirements_match_run(monkeypatch, command, key, flag, blank):
    from training_tracker.launcher import queue

    settings.global_config_path().write_text(f"[run]\n{key} = true\n", encoding="utf-8")
    monkeypatch.setattr(queue, "add", lambda *a, **k: pytest.fail("must not queue"))
    options = [flag, *blank] if blank else []
    with pytest.raises(SystemExit) as error:
        cli.main([*command, *options, "--", "python", "train.py"])
    assert str(error.value) == f"tt run: this project requires {flag}"


@pytest.mark.parametrize(
    "command,count", [(["queue", "add"], 1), (["sweep", "--grid", "lr=0.1,0.2"], 2)]
)
def test_queued_launches_accept_required_intent(monkeypatch, command, count):
    from training_tracker.launcher import queue

    settings.global_config_path().write_text(
        "[run]\nrequire_question = true\nrequire_prediction = true\n", encoding="utf-8"
    )
    requests = []

    def add(request, **kwargs):
        requests.append(request)
        return {"id": "queued"}

    monkeypatch.setattr(queue, "add", add)
    assert (
        cli.main(
            [*command, "--question", "why?", "--predict", "lower loss", "--", "python", "train.py"]
        )
        == 0
    )
    assert len(requests) == count
    assert all(r.question == "why?" and r.prediction == "lower loss" for r in requests)


@pytest.mark.parametrize("explicit,expected", [(None, True), (False, False), (True, True)])
def test_supervisor_strict_interval_and_project_defaults(
    store, monkeypatch, capture_stubs, explicit, expected
):
    settings.global_config_path().write_text(
        'project = "launcher-project"\n[run]\nstrict_device = true\n'
        "[capture]\ntelemetry_interval = 9.0\n",
        encoding="utf-8",
    )
    observed = {}

    class Child:
        pid, returncode = 123, 0

        def __init__(self, argv, **kwargs):
            observed["strict"] = kwargs["env"]["TT_STRICT_DEVICE"]
            self.stdout, self.stderr = io.BytesIO(), io.BytesIO()

        def wait(self, timeout=None):
            return 0

    original = supervisor.Sampler

    def sampler(*args, **kwargs):
        observed["interval"] = kwargs["interval"]
        return original(*args, **kwargs)

    monkeypatch.setattr(supervisor.subprocess, "Popen", Child)
    monkeypatch.setattr(supervisor, "Sampler", sampler)
    result = supervisor.launch(
        supervisor.LaunchRequest(["python", "train.py"], strict_device=explicit, echo=False)
    )
    assert observed == {"strict": "1" if expected else "0", "interval": 9.0}
    assert read_json(result.run_dir / "run.json")["project"] == "launcher-project"
    assert (
        read_json(result.run_dir / "provenance.json")["settings"]["run"]["strict_device"]
        == expected
    )


def test_cli_accepts_required_intent_and_inherits_strict(monkeypatch):
    from types import SimpleNamespace

    settings.global_config_path().write_text(
        "[run]\nrequire_question = true\nrequire_prediction = true\nstrict_device = true\n",
        encoding="utf-8",
    )
    requests = []

    def launch(request):
        requests.append(request)
        return SimpleNamespace(run_id="example", state="finished", exit_code=0)

    monkeypatch.setattr(cli, "launch", launch)
    assert (
        cli.main(
            ["run", "--question", "why?", "--predict", "lower loss", "--", "python", "train.py"]
        )
        == 0
    )
    assert requests[0].strict_device is None


def test_script_project_overrides_launcher_settings_default(store, monkeypatch, capture_stubs):
    from training_tracker._util import atomic_write_json
    from training_tracker.store.layout import RunPaths

    settings.global_config_path().write_text('project = "default-project"\n', encoding="utf-8")
    paths = RunPaths(store / "runs" / "20260101-000000-test")
    paths.ensure()
    atomic_write_json(paths.launch_json, {"project": None})
    monkeypatch.setenv("TT_RUN_DIR", str(paths.root))
    monkeypatch.setenv("TT_SUPERVISED", "1")
    run = tt.init(project="script-project", argv=[])
    assert run.meta["project"] == "script-project"
    run.finish()
