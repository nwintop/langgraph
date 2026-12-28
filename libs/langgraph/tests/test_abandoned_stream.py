"""A `stream()` generator closed by the garbage collector must not deadlock.

Each scenario runs in a subprocess, so that a deadlock fails the test instead of
hanging the test suite. Collection is forced at the point that used to deadlock.
"""

import subprocess
import sys
import threading

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import START, StateGraph

SETUP = """
import gc
import threading
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph

gc.disable()  # only the explicit collections below run


class State(TypedDict, total=False):
    a: int
    b: int


def abandon_stream(checkpointer=None):
    builder = StateGraph(State)
    builder.add_node("a", lambda _: {"a": 1})
    builder.add_node("b", lambda _: {"b": 1})
    # nodes in the same step run on worker threads
    builder.add_edge(START, "a")
    builder.add_edge(START, "b")
    graph = builder.compile(checkpointer=checkpointer)
    stream = graph.stream({"a": 0}, {"configurable": {"thread_id": "1"}})
    next(stream)
    # leave the generator to the cyclic garbage collector
    cycle = [stream]
    cycle.append(cycle)


def join_all_threads():
    for thread in threading.enumerate():
        if thread is not threading.main_thread():
            thread.join()
"""

COLLECT_WHILE_STARTING_THREAD = """
# `Thread.start()` calls this while holding a lock that `Thread.join()` needs
maintain_shutdown_locks = threading._maintain_shutdown_locks


def collect_then_maintain():
    gc.collect()
    maintain_shutdown_locks()


abandon_stream()
threading._maintain_shutdown_locks = collect_then_maintain
thread = threading.Thread(target=lambda: None)
thread.start()
thread.join()
"""

COLLECT_ON_OWN_TASK = """
abandoned = threading.Event()


class Saver(InMemorySaver):
    def put(self, *args):
        abandoned.wait()
        gc.collect()
        return super().put(*args)


abandon_stream(Saver())
abandoned.set()
join_all_threads()
"""

COLLECT_WHILE_HOLDING_LOCK = """
lock = threading.Lock()
collecting = threading.Event()


class Saver(InMemorySaver):
    def put(self, *args):
        collecting.wait()
        with lock:
            return super().put(*args)


abandon_stream(Saver())
with lock:
    collecting.set()
    gc.collect()
join_all_threads()
"""


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(
            COLLECT_WHILE_STARTING_THREAD,
            id="while_starting_thread",
            marks=pytest.mark.skipif(
                sys.version_info >= (3, 13),
                reason="Python 3.13 removed the lock involved",
            ),
        ),
        pytest.param(COLLECT_ON_OWN_TASK, id="on_own_task"),
        pytest.param(COLLECT_WHILE_HOLDING_LOCK, id="while_holding_lock"),
    ],
)
def test_collecting_abandoned_stream_does_not_deadlock(scenario: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", SETUP + scenario],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_closing_stream_waits_for_running_tasks() -> None:
    class State(TypedDict, total=False):
        a: int
        b: int

    release = threading.Event()

    def slow(state: State) -> State:
        get_stream_writer()("started")
        release.wait(5)
        return {"b": 1}

    builder = StateGraph(State)
    builder.add_node("slow", slow)
    builder.add_node("other", lambda state: {"a": 1})
    builder.add_edge(START, "slow")
    builder.add_edge(START, "other")
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "1"}}
    stream = builder.compile(checkpointer=checkpointer).stream(
        {"a": 0}, config, stream_mode="custom"
    )
    assert next(stream) == "started"

    threading.Timer(0.2, release.set).start()
    stream.close()

    saved = checkpointer.get_tuple(config)
    assert saved is not None and saved.pending_writes is not None
    assert "b" in {channel for _, channel, _ in saved.pending_writes}
