"""Telling a run's own process from a later one that was given the same id."""

from __future__ import annotations

import os
import sys
import time

import pytest

from training_tracker.store.reader import process_started, run_process_alive

READABLE = sys.platform == "win32" or sys.platform.startswith("linux")


@pytest.mark.skipif(not READABLE, reason="a process's start time is not read on this system")
def test_the_start_time_of_this_process_is_read():
    began = process_started(os.getpid())
    assert began is not None
    assert time.time() - 6 * 3600 < began <= time.time() + 1


@pytest.mark.skipif(not READABLE, reason="a process's start time is not read on this system")
def test_a_process_that_began_after_the_run_is_not_the_run():
    # A run recorded as started long before this process existed: the id has been reused,
    # so stopping or killing by it would end an unrelated program.
    long_ago = time.time() - 30 * 24 * 3600
    assert run_process_alive(os.getpid(), {"started_at": long_ago}) is False
    assert run_process_alive(os.getpid(), {"started_at": time.time()}) is True


@pytest.mark.skipif(not READABLE, reason="a process's start time is not read on this system")
def test_a_resumed_run_is_told_by_the_start_of_its_latest_session():
    long_ago = time.time() - 30 * 24 * 3600
    resumed = {"started_at": long_ago, "resumes": 1}
    # A record from before sessions were timed says nothing about the latest one.
    assert run_process_alive(os.getpid(), resumed) is True
    assert run_process_alive(os.getpid(), {**resumed, "session_started_at": long_ago}) is False
    assert run_process_alive(os.getpid(), {**resumed, "session_started_at": time.time()}) is True


def test_a_process_that_does_not_exist_has_no_start_time():
    assert process_started(2**30) is None
