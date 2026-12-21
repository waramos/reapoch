"""`tt compare --same`: choosing runs by what they share, and reading a copy in the trash."""

from __future__ import annotations

import json

import pytest

from training_tracker import init
from training_tracker.launcher.cli import main
from training_tracker.store.compare import runs_sharing
from training_tracker.store.reader import RunReader


def make_run(name: str, project: str = "demo", **config) -> RunReader:
    run = init(project=project, name=name, config=config, argv=[])
    for step in range(3):
        run.log({"loss": config["lr"] / (step + 1)}, step=step)
    run.finish()
    return RunReader(run.dir)


@pytest.fixture
def runs(store):
    """Four runs: `b` changes only the learning rate of `a`, `c` the model too, `d` the project."""
    return {
        "a": make_run("a", lr=0.1, model="mlp"),
        "b": make_run("b", lr=0.01, model="mlp"),
        "c": make_run("c", lr=0.01, model="cnn"),
        "d": make_run("d", project="other", lr=0.1, model="mlp"),
    }


def names(found: list[RunReader]) -> list[str]:
    return [reader.meta()["name"] for reader in found]


def test_runs_are_chosen_by_the_fields_they_share(runs):
    a, others = runs["a"], [runs["b"], runs["c"], runs["d"]]
    assert names(runs_sharing(a, others, ["project", "config.model"])) == ["b"]
    assert names(runs_sharing(a, others, ["config.model"])) == ["b", "d"]
    assert names(runs_sharing(a, others, ["config"])) == ["d"]
    assert names(runs_sharing(a, others, ["project"])) == ["b", "c"]
    # Every run here was made in the same environment on the same machine.
    assert names(runs_sharing(a, others, ["environment", "hardware"])) == ["b", "c", "d"]
    assert runs_sharing(a, others, ["project", "config"]) == []


def test_a_field_that_cannot_be_matched_on_is_refused(runs):
    with pytest.raises(ValueError, match="not something runs can be matched on"):
        runs_sharing(runs["a"], [runs["b"]], ["colour"])
    with pytest.raises(ValueError, match="has no config key 'modle'"):
        runs_sharing(runs["a"], [runs["b"]], ["config.modle"])


def test_tt_compare_same_finds_the_others_and_shows_what_was_varied(runs, capsys):
    a, b = runs["a"], runs["b"]
    assert main(["compare", a.id, "--same", "project, config.model"]) == 0
    out = capsys.readouterr().out
    assert f"1 other run(s) recorded the same project, config.model as {a.id}" in out
    assert "what differs: config" in out
    assert "lr " in out and "model" not in out.split("config differences")[1].split("metrics")[0]
    assert f"#/compare?runs={a.id},{b.id}" in out

    assert main(["compare", a.id, "--same", "project,config.model", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [run["id"] for run in result["runs"]] == [a.id, b.id]
    assert result["matched"] == {
        "reference": a.id,
        "same": ["project", "config.model"],
        "found": 1,
        "shown": 1,
    }


def test_the_newest_are_shown_when_more_match_than_the_limit(runs, capsys):
    assert main(["compare", runs["a"].id, "--same", "project", "-n", "1", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [run["name"] for run in result["runs"]] == ["a", "c"]
    assert result["matched"]["found"] == 2 and result["matched"]["shown"] == 1
    assert main(["compare", runs["a"].id, "--same", "project", "-n", "1"]) == 0
    assert "the 1 newest are shown" in capsys.readouterr().out


def test_archived_runs_are_left_out_and_no_match_is_an_error(runs, capsys):
    assert main(["tag", runs["b"].id, "--archive"]) == 0
    assert main(["compare", runs["a"].id, "--same", "project,config.model"]) == 3
    assert "no other run recorded the same project, config.model" in capsys.readouterr().err
    assert main(["compare", runs["a"].id, runs["c"].id, "--same", "project"]) == 2
    assert "--same takes one run" in capsys.readouterr().err
    assert main(["compare", runs["a"].id, "--same", "colour"]) == 2
    assert "not something runs can be matched on" in capsys.readouterr().err
    assert main(["compare", runs["a"].id]) == 2
    assert "at least two runs, or one run and --same" in capsys.readouterr().err


def test_a_copy_in_the_trash_is_compared_where_it_lies(runs, capsys):
    a, b = runs["a"], runs["b"]
    assert main(["rm", a.id]) == 0
    capsys.readouterr()

    assert main(["compare", b.id, f"trash:{a.id}"]) == 0
    out = capsys.readouterr().out
    assert f"trash:{a.id[-4:]}" in out and "last step" in out and "what differs: config" in out
    assert main(["compare", b.id, f"trash:{a.id}", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [run["id"] for run in result["runs"]] == [b.id, f"trash:{a.id}"]

    # Read, and nothing else: no command that acts on a run takes a copy from the trash.
    with pytest.raises(SystemExit, match="no run matches"):
        main(["tag", f"trash:{a.id}", "--add", "x"])
    assert main(["show", f"trash:{a.id}"]) == 3
    assert "no run matches" in capsys.readouterr().err
    assert main(["compare", b.id, "trash:nope"]) == 3
    assert "nothing in the trash matches" in capsys.readouterr().err


def test_tt_ls_json_lists_the_runs_tt_ls_lists(runs, capsys):
    assert main(["tag", runs["b"].id, "--archive"]) == 0
    capsys.readouterr()
    assert main(["ls", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {row["name"] for row in listed} == {"a", "c", "d"}, "an archived run needs --all"
    assert main(["ls", "--all", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 4
    assert main(["ls", "--all", "--json", "-n", "2"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
