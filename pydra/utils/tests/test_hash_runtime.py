"""Runtime objects: keyed by type when a task's code reads them, refused as inputs."""

import concurrent.futures
import contextvars
import dataclasses
import io
import logging
import multiprocessing
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import typing as ty

import pytest

from pydra.compose import python
from pydra.engine.submitter import Submitter
from pydra.utils.hash import Cache, UnhashableError, hash_function, hash_single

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
    ],
)
def test_open_handles_are_refused(make, tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("x")
    with make(path) as handle, pytest.raises(UnhashableError, match="path"):
        hash_function(handle)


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


CONFIG = {"db": sqlite3.connect(":memory:", check_same_thread=False), "threshold": 0.5}


@python.define
def AboveThreshold(x: float) -> bool:
    return x > CONFIG["threshold"]


def test_a_value_beside_a_resource_in_a_global_stays_keyed(tmp_path):
    cache = tmp_path / "cache"
    try:
        with Submitter(worker="debug", cache_root=cache) as sub:
            assert sub(AboveThreshold(x=0.7)).outputs.out is True
        CONFIG["threshold"] = 0.9
        with Submitter(worker="debug", cache_root=cache) as sub:
            assert sub(AboveThreshold(x=0.7)).outputs.out is False
    finally:
        CONFIG["threshold"] = 0.5


_MODULE = """
import sqlite3
from pydra.compose import python

CONFIG = {{"db": sqlite3.connect(":memory:"), "threshold": {threshold}}}


@python.define
def AboveThreshold(x: float) -> bool:
    return x > CONFIG["threshold"]
"""

_RUN = """
import sys
sys.path.insert(0, sys.argv[1])
from pydra.engine.submitter import Submitter
from cfgmod import AboveThreshold

with Submitter(worker="debug", cache_root=sys.argv[2]) as sub:
    print(sub(AboveThreshold(x=0.7)).outputs.out)
"""


def test_an_edited_value_beside_a_resource_recomputes_in_a_new_process(tmp_path):
    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    outs = []
    for threshold in ("0.5", "0.9"):
        (src / "cfgmod.py").write_text(_MODULE.format(threshold=threshold))
        proc = subprocess.run(
            [sys.executable, "-c", _RUN, str(src), str(cache)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        outs.append(proc.stdout.strip().splitlines()[-1])
    assert outs == ["True", "False"]


class Holder:
    def __init__(self, out):
        self.out = out


@dataclasses.dataclass
class Settings:
    rate: int = 1
    stream: ty.TextIO = sys.stderr


@pytest.mark.parametrize(
    "make",
    [
        lambda: sys.stdout,
        lambda: sys.__stdout__,
        lambda: Holder(sys.stdout),
        lambda: logging.StreamHandler(),
        lambda: Settings(),
    ],
)
def test_standard_streams_and_handlers_hash(make):
    assert hash_function(make()) == hash_function(make())


def test_standard_streams_hash_by_name():
    assert hash_function(sys.stdout) == hash_function(sys.__stdout__)
    assert hash_function(sys.stdout) != hash_function(sys.stderr)
    assert hash_function(Holder(sys.stdout)) != hash_function(Holder(sys.stderr))
    assert hash_function(Settings(rate=1)) != hash_function(Settings(rate=2))


def test_handlers_hash_by_type_and_level():
    assert hash_function(logging.StreamHandler(sys.stdout)) == hash_function(
        logging.StreamHandler(sys.stderr)
    )
    quiet = logging.StreamHandler()
    quiet.setLevel(logging.ERROR)
    assert hash_function(quiet) != hash_function(logging.StreamHandler())
    assert hash_function(logging.StreamHandler()) != hash_function(
        logging.NullHandler()
    )


def test_a_progress_bar_hashes():
    tqdm = pytest.importorskip("tqdm")
    with tqdm.tqdm(total=1, file=sys.__stderr__) as bar:
        hash_function(bar)


@pytest.mark.parametrize(
    "make",
    [
        lambda p: tempfile.SpooledTemporaryFile(),  # noqa: SIM115
        lambda p: open(p, "rb"),  # noqa: SIM115
    ],
)
def test_real_handles_are_refused_as_inputs(make, tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"x")
    with make(path) as handle, pytest.raises(UnhashableError):
        _ = Echo(x=handle)._checksum


@python.define
def EchoCV(x: ty.Any) -> int:
    return _CV.get()


def test_a_value_read_as_a_global_is_still_refused_as_an_input():
    with pytest.raises(UnhashableError):
        _ = EchoCV(x=_CV)._checksum


class Gate:
    """Hashes only once the other thread has finished"""

    def __init__(self):
        self.inside, self.done = threading.Event(), threading.Event()

    def __bytes_repr__(self, cache):
        self.inside.set()
        assert self.done.wait(timeout=60)
        yield b"gate"


_GATE = Gate()
_GATED = (_GATE, contextvars.ContextVar("gated"))


@python.define
def UsesGated(x: int) -> int:
    return x + len(_GATED)


def test_code_walk_leniency_does_not_reach_an_input_hashed_concurrently():
    outcome = {}

    def walk():
        outcome["walk"] = UsesGated(x=1)._checksum

    thread = threading.Thread(target=walk)
    thread.start()
    try:
        assert _GATE.inside.wait(timeout=60)
        with pytest.raises(UnhashableError):
            _ = Echo(x=_GATED[1])._checksum
    finally:
        _GATE.done.set()
        thread.join(timeout=60)
    assert isinstance(outcome.get("walk"), str)


def test_equal_hash_keys_hash_equal_in_any_order():
    a, b = Key(1), Key(1)
    assert hash_function({a: 1, b: 2}) == hash_function({b: 2, a: 1})


def test_a_leniently_hashed_value_is_not_reused_strictly():
    cache, var = Cache(), contextvars.ContextVar("memo")
    with cache.lenient():
        hash_single(var, cache)
    with pytest.raises(UnhashableError):
        hash_single(var, cache)
