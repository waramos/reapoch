"""The per-case reader of the Lausanne example, on invented results (no scans, no network).

Every id here is made up: the reader is tried on the shape of `test_subjects.json`, never on
the dataset.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "lausanne_mra"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / file)
    module = importlib.util.module_from_spec(spec)
    # Registered by name: dataclasses look their module up.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cases = _load("lausanne_cases", "cases.py")


# --- invented results ------------------------------------------------------------------------


def lesion(extent: float, found: bool, peak: float | None = None) -> dict:
    record = {"centre_mm": [1.0, 2.0, 3.0], "extent_mm": extent, "found": found}
    if peak is not None:
        record["max_prob"] = peak
    return record


def scan(name: str, score: float, lesions: tuple = (), false_positives: int = 0) -> dict:
    return {
        "scan": name,
        "lesions": len(lesions),
        "detected": sum(1 for item in lesions if item["found"]),
        "false_positives": false_positives,
        "max_prob": score,
        "candidates": [],
        "lesion_list": list(lesions),
    }


def subject(name: str, *scans: dict) -> dict:
    group = "patient" if any(s["lesions"] for s in scans) else "control"
    return {"subject": name, "group": group, "scans": list(scans)}


def document(*subjects: dict, **extra) -> dict:
    return {"chosen_epoch": 3, "subjects": list(subjects), **extra}


def cohort(found: dict[str, bool] | None = None, alarms: dict[str, int] | None = None) -> dict:
    """Six subjects, three with lesions; `found` and `alarms` change single outcomes by name."""
    found = {"w": True, "x": False, "y": False, "z": False, **(found or {})}
    alarms = {"amber": 0, "birch": 1, "cedar": 0, "dune": 2, "elm": 0, "fern": 0, **(alarms or {})}
    return document(
        subject(
            "amber",
            scan("amber-1", 0.9, (lesion(12.0, found["w"], 0.9),), alarms["amber"]),
        ),
        subject(
            "birch",
            scan("birch-1", 0.377, (lesion(6.0, found["x"], 0.377),), alarms["birch"]),
        ),
        subject(
            "cedar",
            scan("cedar-1", 0.3771, (lesion(8.0, found["y"], 0.0), lesion(3.0, found["z"], 0.8))),
            scan("cedar-2", 0.1, (), alarms["cedar"]),
        ),
        subject("dune", scan("dune-1", 0.3769, (), alarms["dune"])),
        subject("elm", scan("elm-1", 0.2, (), alarms["elm"])),
        subject("fern", scan("fern-1", 0.377, (), alarms["fern"])),
    )


def summary_of(doc: dict, **options) -> dict:
    return cases.summarise(*cases.flatten(doc), **options)


def printed(function, *args) -> str:
    out = io.StringIO()
    function(*args, file=out)
    return out.getvalue()


# --- the two tables --------------------------------------------------------------------------


def test_flatten_gives_one_row_per_subject_and_one_per_lesion() -> None:
    subjects, lesions = cases.flatten({**cohort(), "aggregate": "mean", "anything": [1, 2]})

    assert [row["subject"] for row in subjects] == [
        "amber",
        "birch",
        "cedar",
        "dune",
        "elm",
        "fern",
    ]
    cedar = subjects[2]
    # A subject's score is its highest scan and its counts are sums over its scans.
    assert cedar == {
        "subject": "cedar",
        "group": "patient",
        "has_lesion": True,
        "top_score": 0.3771,
        "lesions": 2,
        "detected": 0,
        "false_positives": 0,
        "found": False,
    }
    assert subjects[3]["has_lesion"] is False
    assert [(row["subject"], row["scan"], row["position"]) for row in lesions] == [
        ("amber", "amber-1", 0),
        ("birch", "birch-1", 0),
        ("cedar", "cedar-1", 0),
        ("cedar", "cedar-1", 1),
    ]
    assert lesions[3] == {
        "subject": "cedar",
        "scan": "cedar-1",
        "position": 1,
        "extent_mm": 3.0,
        "max_prob": 0.8,
        "found": False,
    }


# --- proportions -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (0, 10, 0.0, 0.2775),
        (5, 10, 0.2366, 0.7634),
        (10, 10, 0.7225, 1.0),
        (1, 28, 0.0063, 0.1771),
        (81, 263, 0.2553, 0.3662),
    ],
)
def test_wilson_interval_matches_known_values(k: int, n: int, low: float, high: float) -> None:
    interval = cases.wilson(k, n)

    assert (interval["k"], interval["n"]) == (k, n)
    assert interval["low"] == pytest.approx(low, abs=5e-5)
    assert interval["high"] == pytest.approx(high, abs=5e-5)


def test_wilson_gives_no_interval_for_nothing_counted() -> None:
    assert cases.wilson(0, 0) == {"k": 0, "n": 0, "low": None, "high": None}


def test_summary_reports_each_proportion_as_k_of_n() -> None:
    summary = summary_of(cohort())

    assert summary["item_sensitivity"] == cases.wilson(1, 4)
    assert summary["case_sensitivity"] == cases.wilson(1, 3)
    # False positives are counts in cases, not a proportion: no interval is made of them.
    assert summary["alarms"] == {
        "total": 3,
        "cases_with_any": 2,
        "in_negatives": 2,
        "negatives_with_any": 1,
        "most": 2,
    }
    text = printed(cases.print_summary, summary)
    assert "1 of 4 (95% interval 4.6% to 69.9%)" in text
    assert "1 of 3 (95% interval 6.1% to 79.2%)" in text


# --- ties ------------------------------------------------------------------------------------


def test_ties_are_counted_exactly_and_within_the_resolution() -> None:
    ties = summary_of(cohort(), resolution=0.01)["ties"]

    # birch and fern hold exactly 0.377; cedar and dune are within a hair of it.
    assert ties["exact"] == 2
    assert ties["common"] == [{"low": 0.3769, "high": 0.3771, "count": 4, "positive": 2}]
    assert ties["alone"] == 2
    assert "0.3769 to 0.3771 x4 (2 positive)" in printed(cases.print_summary, summary_of(cohort()))


def test_a_cluster_is_not_split_by_the_edge_of_a_rounding_grid() -> None:
    # Rounded to 0.01 these four would read as two values, 0.09 and 0.10, where there is one.
    step = [0.0942, 0.0944, 0.0953, 0.0958]
    doc = document(*(subject(f"s{i}", scan(f"s{i}-1", score)) for i, score in enumerate(step)))

    ties = summary_of(doc, resolution=0.01)["ties"]

    assert ties["common"] == [{"low": 0.0942, "high": 0.0958, "count": 4, "positive": 0}]
    assert ties["alone"] == 0


def test_auc_range_follows_the_pairs_closer_than_the_resolution() -> None:
    ties = summary_of(cohort(), resolution=0.01)["ties"]

    # Nine pairs: five clear wins, and four within 0.01 of which one is an exact tie.
    assert (ties["pairs"], ties["close_pairs"]) == (9, 4)
    assert (ties["clear_wins"], ties["clear_pairs"]) == (5, 5)
    # Of the four close pairs the positive is a hair higher in three: an AUC made of those
    # rests on differences nothing acts on, and the report must show how much of it does.
    assert ties["close_wins"] == 3
    text = printed(cases.print_summary, summary_of(cohort()))
    assert "closer than 0.01: the positive is the higher in 3 of 4" in text
    assert "further apart: the positive is the higher in 5 of 5" in text
    assert ties["auc"] == pytest.approx(8.5 / 9)
    assert ties["auc_low"] == pytest.approx(5 / 9)
    assert ties["auc_high"] == pytest.approx(1.0)


def test_a_finer_resolution_narrows_the_auc_range() -> None:
    ties = summary_of(cohort(), resolution=0.00005)["ties"]

    assert ties["close_pairs"] == 1
    assert ties["auc_low"] == pytest.approx(8 / 9)
    assert ties["auc_high"] == pytest.approx(1.0)
    assert ties["common"] == [{"low": 0.377, "high": 0.377, "count": 2, "positive": 1}]
    assert ties["alone"] == 4


def test_auc_is_absent_without_both_kinds_of_case() -> None:
    only_controls = document(subject("gale", scan("gale-1", 0.4)))

    ties = summary_of(only_controls)["ties"]

    assert (ties["pairs"], ties["auc"], ties["auc_low"], ties["auc_high"]) == (0, None, None, None)
    assert "no pairs" in printed(cases.print_summary, summary_of(only_controls))


# --- sizes and peaks -------------------------------------------------------------------------


def test_sizes_put_found_beside_missed() -> None:
    summary = summary_of(cohort(found={"z": True}), bands=(5.0, 10.0))
    sizes = summary["sizes"]

    # The 3 mm lesion is found while the 8 mm and 6 mm ones are missed: size does not explain it.
    assert sizes["smallest_found"] == 3.0
    assert sizes["largest_missed"] == 8.0
    assert sizes["missed_no_smaller_than_a_found"] == 2
    assert sizes["bands"] == [
        {"from": None, "to": 5.0, "found": 1, "n": 1},
        {"from": 5.0, "to": 10.0, "found": 0, "n": 2},
        {"from": 10.0, "to": None, "found": 1, "n": 1},
    ]
    text = printed(cases.print_summary, summary)
    assert "under 5" in text and "5 to 10" in text and "10 and over" in text
    assert "all          1 of 4 found" in printed(
        cases.print_summary, summary_of(cohort(), bands=())
    )


def test_peaks_tell_never_seen_from_seen_and_lost() -> None:
    missed = [lesion(5.0, False, peak) for peak in (0.0, 0.0004, 0.3768, 0.3769, 0.8)]
    doc = document(subject("hazel", scan("hazel-1", 0.9, (*missed, lesion(9.0, True, 0.9)))))

    summary = summary_of(doc, threshold=0.5, resolution=0.01)

    # Two got nothing, two sit together below the threshold, and one was above it yet missed:
    # the first two the model never saw, the last the scoring lost.
    peaks = summary["peaks"]
    assert (peaks["missed"], peaks["with_peak"]) == (5, 5)
    assert (peaks["nothing"], peaks["below"], peaks["above"]) == (2, 2, 1)
    assert peaks["highest"] == 0.8
    assert peaks["common"] == [{"low": 0.3768, "high": 0.3769, "count": 2}]
    assert peaks["alone"] == 1
    assert "0.3768 to 0.3769 x2" in printed(cases.print_summary, summary)


def test_a_file_without_peaks_says_what_it_cannot_tell() -> None:
    old = cohort()
    for person in old["subjects"]:
        for one in person["scans"]:
            for record in one["lesion_list"]:
                del record["max_prob"]

    summary = summary_of(old)

    assert summary["peaks"] is None
    assert all(row["peak"] is None for row in summary["worst"]["missed"])
    assert summary["item_sensitivity"] == cases.wilson(1, 4)
    assert "no peak" in printed(cases.print_summary, summary)


def test_worst_cases_are_named() -> None:
    worst = summary_of(cohort(), top=2)["worst"]

    assert worst["missed"] == [
        {"item": "cedar / cedar-1 / 0", "size": 8.0, "peak": 0.0},
        {"item": "birch / birch-1 / 0", "size": 6.0, "peak": 0.377},
    ]
    assert worst["negatives"] == [
        {"case": "fern", "score": 0.377, "alarms": 0},
        {"case": "dune", "score": 0.3769, "alarms": 2},
    ]
    text = printed(cases.print_summary, summary_of(cohort(), top=2))
    assert "cedar / cedar-1 / 0" in text
    assert "fern" in text


def test_the_roles_fit_a_table_of_another_task() -> None:
    # Photographs and the birds in them: nothing in the summary is about scans.
    photos = [
        {"photo": "p1", "confidence": 0.9, "has_bird": True, "any_right": True, "extra_boxes": 0},
        {"photo": "p2", "confidence": 0.4, "has_bird": True, "any_right": False, "extra_boxes": 1},
        {"photo": "p3", "confidence": 0.6, "has_bird": False, "any_right": False, "extra_boxes": 2},
    ]
    birds = [
        {"photo": "p1", "box": 0, "pixels": 400.0, "best": 0.9, "right": True},
        {"photo": "p2", "box": 0, "pixels": 30.0, "best": 0.4, "right": False},
    ]
    roles = cases.Roles(
        case="photo",
        score="confidence",
        positive="has_bird",
        hit="any_right",
        alarms="extra_boxes",
        parent="photo",
        item=("box",),
        size="pixels",
        peak="best",
        item_hit="right",
        cases="photos",
        items="birds",
        unit="px",
    )

    summary = cases.summarise(photos, birds, bands=(100.0,), roles=roles)

    assert summary["item_sensitivity"] == cases.wilson(1, 2)
    assert summary["ties"]["auc"] == pytest.approx(0.5)
    assert (summary["ties"]["clear_wins"], summary["ties"]["clear_pairs"]) == (1, 2)
    assert summary["worst"]["missed"] == [{"item": "p2 / 0", "size": 30.0, "peak": 0.4}]
    assert summary["worst"]["negatives"] == [{"case": "p3", "score": 0.6, "alarms": 2}]
    text = printed(cases.print_summary, summary)
    assert "3 photos" in text and "2 birds" in text and "px" in text
    assert "lesion" not in text and "subject" not in text


# --- the exact test --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("down", "up", "p"),
    [
        (0, 0, 1.0),
        (0, 1, 1.0),
        (0, 5, 0.0625),
        (0, 6, 0.03125),
        (6, 0, 0.03125),
        (1, 9, 0.021484375),
        (2, 8, 0.109375),
        (3, 3, 1.0),
    ],
)
def test_sign_test_is_exact_and_two_sided(down: int, up: int, p: float) -> None:
    result = cases.sign_test(down, up)

    assert result["flips"] == down + up
    assert result["p"] == pytest.approx(p, abs=1e-12)


def test_sign_test_states_how_many_flips_could_say_anything() -> None:
    # Five flips all one way give 0.0625 and six give 0.03125: six is the least at 0.05.
    assert cases.sign_test(1, 1)["needed"] == 6
    assert cases.sign_test(1, 1, alpha=0.01)["needed"] == 8


# --- pairing ---------------------------------------------------------------------------------


def test_pairing_a_file_with_itself_finds_nothing_to_compare() -> None:
    result = cases.pair(cohort(), cohort())

    assert result["refused"] is None
    assert result["cases"] == {"matched": 6, "left_only": [], "right_only": []}
    assert result["items"] == {"matched": 4, "left_only": [], "right_only": []}
    found = result["found"]
    assert (found["both"], found["lost"], found["gained"], found["neither"]) == (1, 0, 0, 3)
    assert found["flipped"] == []
    assert result["alarms"]["changed"] == []
    assert result["scores"] == {"differ": 0, "largest": 0.0}
    assert "same decision" in result["conclusion"]
    assert "same decision" in printed(cases.print_pair, result)


def test_pairing_counts_the_flips_and_names_them() -> None:
    left = cohort()
    right = cohort(found={"w": False, "x": True, "y": True}, alarms={"birch": 0, "elm": 3})

    result = cases.pair(left, right)

    found = result["found"]
    assert (found["both"], found["lost"], found["gained"], found["neither"]) == (0, 1, 2, 1)
    assert found["flipped"] == [
        {"item": "amber / amber-1 / 0", "size": 12.0, "change": "lost"},
        {"item": "birch / birch-1 / 0", "size": 6.0, "change": "gained"},
        {"item": "cedar / cedar-1 / 0", "size": 8.0, "change": "gained"},
    ]
    assert found["test"]["flips"] == 3
    assert found["test"]["p"] == pytest.approx(1.0)
    alarms = result["alarms"]
    assert (alarms["left"], alarms["right"], alarms["up"], alarms["down"]) == (3, 5, 1, 1)
    assert alarms["changed"] == [
        {"case": "birch", "left": 1, "right": 0},
        {"case": "elm", "left": 0, "right": 3},
    ]
    # Three flips cannot reach 0.05 whichever way they go, and the report must say so.
    assert "nothing can be concluded" in result["conclusion"]
    text = printed(cases.print_pair, result)
    assert "amber / amber-1 / 0" in text
    assert "at least 6" in text


def test_enough_flips_one_way_are_reported_as_a_difference() -> None:
    def many(found: bool) -> dict:
        return document(
            *(
                subject(f"s{i}", scan(f"s{i}-1", 0.6, (lesion(5.0 + i, found, 0.6),)))
                for i in range(6)
            )
        )

    result = cases.pair(many(False), many(True))

    assert (result["found"]["lost"], result["found"]["gained"]) == (0, 6)
    assert result["found"]["test"]["p"] == pytest.approx(0.03125)
    assert "nothing can be concluded" not in result["conclusion"]
    assert "6 gained" in result["conclusion"]


def test_pairing_refuses_unequal_case_sets() -> None:
    left = cohort()
    right = cohort(found={"x": True})
    right["subjects"] = right["subjects"][1:] + [subject("gale", scan("gale-1", 0.4))]

    result = cases.pair(left, right)

    assert result["cases"] == {"matched": 5, "left_only": ["amber"], "right_only": ["gale"]}
    assert result["items"]["left_only"] == ["amber / amber-1 / 0"]
    assert result["refused"]
    assert result["found"] is None and result["alarms"] is None
    assert "not the same" in result["conclusion"]
    assert "amber" in printed(cases.print_pair, result)


def test_pairing_uses_the_intersection_only_when_asked() -> None:
    left = cohort()
    right = cohort(found={"x": True})
    right["subjects"] = right["subjects"][1:]

    result = cases.pair(left, right, intersect=True)

    assert result["refused"] is None
    assert result["used"] == "intersection"
    found = result["found"]
    assert (found["both"], found["lost"], found["gained"], found["neither"]) == (0, 0, 1, 2)
    assert "intersection" in printed(cases.print_pair, result)


def test_pairing_refuses_lesions_that_are_not_the_same_lesions() -> None:
    left = cohort()
    right = cohort()
    right["subjects"][1]["scans"][0]["lesion_list"][0]["extent_mm"] = 6.5

    result = cases.pair(left, right, intersect=True)

    # The same key with another size is another annotation: no flag makes that comparable.
    assert result["truth_differs"] == ["birch / birch-1 / 0"]
    assert result["refused"]
    assert result["found"] is None


# --- the command line ------------------------------------------------------------------------


def _write(folder: Path, name: str, doc: dict) -> Path:
    path = folder / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_command_line_prints_a_summary_and_writes_nothing(tmp_path, capsys) -> None:
    file = _write(tmp_path, "one.json", cohort())
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}

    assert cases.main([str(file)]) == 0

    out = capsys.readouterr().out
    assert "6 subjects" in out and "4 lesions" in out
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_command_line_prints_json_on_request(tmp_path, capsys) -> None:
    file = _write(tmp_path, "one.json", cohort())

    assert cases.main([str(file), "--json", "--threshold", "0.3", "--resolution", "0.05"]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert (summary["threshold"], summary["resolution"]) == (0.3, 0.05)
    # At 0.3 the 0.377 peak is above the threshold, so the scoring lost that lesion too.
    assert summary["peaks"]["above"] == 2


def test_command_line_pairs_two_files(tmp_path, capsys) -> None:
    left = _write(tmp_path, "left.json", cohort())
    right = _write(tmp_path, "right.json", cohort(found={"x": True}))

    assert cases.main([str(left), str(right)]) == 0
    assert "birch / birch-1 / 0" in capsys.readouterr().out

    assert cases.main([str(left), str(right), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["found"]["gained"] == 1


def test_command_line_fails_when_it_refuses_to_pair(tmp_path, capsys) -> None:
    left = _write(tmp_path, "left.json", cohort())
    shorter = cohort()
    shorter["subjects"] = shorter["subjects"][:5]
    right = _write(tmp_path, "right.json", shorter)

    assert cases.main([str(left), str(right)]) == 1
    assert "not the same" in capsys.readouterr().out

    assert cases.main([str(left), str(right), "--intersection"]) == 0
