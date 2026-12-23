"""Runtime objects: keyed by binding when a task's code reads them, refused as inputs."""

import concurrent.futures
import contextvars
import io
import logging
import multiprocessing
import socket
import sqlite3
import sys
import typing as ty

import pytest

from pydra.compose import python
from pydra.engine.submitter import Submitter
from pydra.utils.hash import UnhashableError, hash_function

_CV: contextvars.ContextVar = contextvars.ContextVar("cv", default=1)
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)
_DB = sqlite3.connect(":memory:", check_same_thread=False)


@python.define
def UsesCV(x: int) -> int:
    return x + _CV.get()


@python.define
def UsesPool(x: int) -> int:
    return _POOL.submit(lambda: x + 1).result()


@python.define
def UsesDB(x: int) -> int:
    return _DB.execute("select ?", (x,)).fetchone()[0]


@python.define
def Echo(x: ty.Any) -> str:
    return type(x).__name__


@pytest.mark.parametrize("task, out", [(UsesCV, 2), (UsesPool, 2), (UsesDB, 1)])
def test_task_reading_a_runtime_global_runs(task, out, tmp_path):
    with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
        result = sub(task(x=1))
    assert not result.errored, result.errors
    assert result.outputs.out == out


def test_runtime_object_as_an_input_is_refused():
    with pytest.raises(UnhashableError):
        _ = Echo(x=contextvars.ContextVar("v"))._checksum


def test_multiprocessing_locks_hash_by_type():
    assert hash_function(multiprocessing.Lock()) == hash_function(
        multiprocessing.Lock()
    )


def test_dict_views_hash_by_contents():
    d, e = {"a": 1, "b": 2}, {"a": 1, "b": 3}
    for view in ("keys", "values", "items"):
        assert hash_function(getattr(d, view)()) == hash_function(
            getattr(dict(d), view)()
        )
    assert hash_function(d.values()) != hash_function(e.values())
    assert hash_function(d.items()) != hash_function(e.items())
    assert hash_function({"a": 1}.keys()) != hash_function({"b": 1}.keys())
    assert hash_function(d.keys()) != hash_function(list(d.keys()))


@pytest.mark.parametrize(
    "make",
    [
        lambda p: open(p),  # noqa: SIM115
        lambda p: open(p, "rb"),  # noqa: SIM115
        lambda p: open(p, "rb", buffering=0),  # noqa: SIM115
        lambda p: socket.socket(),
        lambda p: sys.stdout,
    ],
)
def test_open_handles_are_refused(make, tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("x")
    handle = make(path)
    try:
        with pytest.raises(UnhashableError, match="path"):
            hash_function(handle)
    finally:
        if handle is not sys.stdout:
            handle.close()


def test_in_memory_streams_hash_by_contents():
    assert hash_function(io.BytesIO(b"a")) == hash_function(io.BytesIO(b"a"))
    assert hash_function(io.BytesIO(b"a")) != hash_function(io.BytesIO(b"b"))
    assert hash_function(io.StringIO("a")) != hash_function(io.StringIO("b"))


class Key:
    def __init__(self, n):
        self.n = n


def test_unorderable_mapping_keys_hash_deterministically():
    a, b = Key(1), Key(2)
    assert hash_function({a: 1, b: 2}) == hash_function({b: 2, a: 1})
    assert hash_function({a: 1, b: 2}) != hash_function({a: 2, b: 1})


def test_logger_with_placeholder_children_hashes():
    logging.getLogger("pydra-hash-ph.a")
    logging.getLogger("pydra-hash-ph.b")
    holder = logging.Logger.manager.loggerDict["pydra-hash-ph"]
    assert isinstance(holder, logging.PlaceHolder)
    assert hash_function(holder) == hash_function(holder)
    child = logging.getLogger("pydra-hash-ph.a")
    assert hash_function(child) != hash_function(logging.getLogger("pydra-hash-ph.b"))
