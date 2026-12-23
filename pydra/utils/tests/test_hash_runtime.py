"""Runtime objects: a task whose inputs or code reach one runs uncached."""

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

from pydra.compose import python, workflow
from pydra.engine.submitter import Submitter
from pydra.utils.hash import UnhashableError, hash_function
from pydra.utils.identity import is_uncacheable, record_checksum, task_record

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


def uncacheable(task) -> bool:
    return is_uncacheable(task_record(task))


def test_a_runtime_object_input_makes_the_task_uncacheable():
    task = Echo(x=contextvars.ContextVar("v"))
    assert uncacheable(task)
    assert task._checksum != task._checksum
    assert not uncacheable(Echo(x=1))
    assert Echo(x=1)._checksum == Echo(x=1)._checksum


def test_a_task_reading_a_runtime_global_is_uncacheable():
    assert uncacheable(UsesCV(x=1))
    assert uncacheable(UsesDB(x=1))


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


def test_a_value_beside_a_resource_in_a_global_reruns(tmp_path):
    assert uncacheable(AboveThreshold(x=0.7))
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
def test_real_handles_make_an_input_uncacheable(make, tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"x")
    with make(path) as handle:
        assert uncacheable(Echo(x=handle))


class Gate:
    """Hashes only once the other thread has finished"""

    def __init__(self):
        self.inside, self.done = threading.Event(), threading.Event()

    def __bytes_repr__(self, cache):
        self.inside.set()
        assert self.done.wait(timeout=60)
        yield b"gate"


def test_marking_one_task_uncacheable_leaves_a_concurrent_task_cacheable():
    gate, records = Gate(), {}
    cached = Echo(x=gate)
    thread = threading.Thread(target=lambda: records.update(cached=task_record(cached)))
    thread.start()
    try:
        assert gate.inside.wait(timeout=60)
        uncached = Echo(x=contextvars.ContextVar("concurrent"))
        assert uncacheable(uncached)
    finally:
        gate.done.set()
        thread.join(timeout=60)
    assert not is_uncacheable(records["cached"])
    assert cached._uncacheable is None
    assert uncached._uncacheable is not None


def test_the_leaf_is_logged_once_at_info(caplog):
    task = AboveThreshold(x=0.7)
    with caplog.at_level(logging.INFO, logger="pydra"):
        task_record(task)
        task_record(task)
    logged = [r for r in caplog.records if "runs uncached" in r.getMessage()]
    assert len(logged) == 1 and logged[0].levelno == logging.INFO
    message = logged[0].getMessage()
    assert "'CONFIG'" in message and "builtins.dict -> sqlite3.Connection" in message


@python.define
def Consume(g: ty.Any, log: str) -> int:
    with open(log, "a") as f:
        f.write("ran\n")
    return sum(g)


def test_a_generator_input_runs_uncached_every_time(tmp_path):
    log = tmp_path / "log"
    dirs = []
    for _ in range(2):
        with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
            result = sub(Consume(g=(i for i in range(3)), log=str(log)))
        assert not result.errored, result.errors
        assert result.outputs.out == 3
        dirs.append(result.cache_dir)
    assert log.read_text().splitlines() == ["ran", "ran"]
    assert dirs[0] != dirs[1]


def make_reader(path):
    conn = sqlite3.connect(path, check_same_thread=False)

    @python.define
    def Read(x: int) -> int:
        return x + conn.execute("select v from t").fetchone()[0]

    return Read


def test_closures_over_different_connections_do_not_share_results(tmp_path):
    readers = []
    for name, v in (("a", 10), ("b", 20)):
        db = sqlite3.connect(tmp_path / f"{name}.db")
        db.execute("create table t (v int)")
        db.execute("insert into t values (?)", (v,))
        db.commit()
        db.close()
        readers.append(make_reader(str(tmp_path / f"{name}.db")))
    outs = []
    for reader in readers:
        with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
            outs.append(sub(reader(x=1)).outputs.out)
    assert outs == [11, 21]


class Opaque:
    """A picklable value that declares it has no faithful hash"""

    def __bytes_repr__(self, cache):
        raise UnhashableError("opaque")


@python.define
def Source(token: ty.Any, log: str) -> int:
    with open(log, "a") as f:
        f.write("source\n")
    return 5


@python.define
def Sink(y: int, log: str) -> int:
    with open(log, "a") as f:
        f.write("sink\n")
    return y + 1


@workflow.define(outputs=["out"])
def SourceToSink(token: ty.Any, log: str) -> int:
    source = workflow.add(Source(token=token, log=log))
    sink = workflow.add(Sink(y=source.out, log=log))
    return sink.out


def test_a_task_downstream_of_an_uncached_task_is_served_from_the_cache(tmp_path):
    assert uncacheable(Source(token=Opaque(), log="x"))
    log = tmp_path / "log"
    for _ in range(2):
        with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
            result = sub(SourceToSink(token=Opaque(), log=str(log)))
        assert not result.errored, result.errors
        assert result.outputs.out == 6
    assert log.read_text().splitlines() == ["source", "sink", "source"]


def test_an_uncached_task_as_an_input_makes_its_consumer_uncacheable():
    inner = Echo(x=contextvars.ContextVar("inner"))
    assert uncacheable(Echo(x=inner))
    with pytest.raises(UnhashableError, match="runs uncached"):
        hash_function(inner)


def test_an_uncacheable_checksum_differs_from_a_cacheable_one():
    task = Echo(x=contextvars.ContextVar("v"))
    record = task_record(task)
    digest = record["inputs"]["x"]
    assert digest.startswith("uncacheable:")
    assert record_checksum(record) != record_checksum(task_record(Echo(x=1)))


def test_equal_hash_keys_hash_equal_in_any_order():
    a, b = Key(1), Key(1)
    assert hash_function({a: 1, b: 2}) == hash_function({b: 2, a: 1})


def test_the_absent_definition_of_an_uncacheable_task_is_unique():
    from pydra.engine.absent import task_definition

    kind, first = task_definition(UsesCV(x=1))
    assert kind == "python" and first.startswith("uncacheable:")
    assert task_definition(UsesCV(x=1))[1] != first


@python.define
def ReadValue(conn: ty.Any, log: str) -> int:
    with open(log, "a") as f:
        f.write("read\n")
    return conn.execute("select v from t").fetchone()[0]


@workflow.define(outputs=["out"])
def ReadDb(db: str, log: str) -> int:
    read = workflow.add(
        ReadValue(conn=sqlite3.connect(db, check_same_thread=False), log=log)
    )
    return read.out


def test_a_workflow_holding_an_uncached_node_is_not_served_whole(tmp_path):
    db, log = tmp_path / "v.db", tmp_path / "log"
    conn = sqlite3.connect(db)
    conn.execute("create table t (v int)")
    conn.execute("insert into t values (1)")
    conn.commit()
    outs = []
    for value in (1, 2):
        conn.execute("update t set v = ?", (value,))
        conn.commit()
        with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
            result = sub(ReadDb(db=str(db), log=str(log)))
        assert not result.errored, result.errors
        outs.append(result.outputs.out)
    conn.close()
    assert outs == [1, 2]
    assert log.read_text().splitlines() == ["read", "read"]


@python.define(outputs=["x", "done"])
def Settle(x: int, token: ty.Any) -> tuple[int, bool]:
    return min(x + 1, 3), False


@python.define(outputs=["x", "done"])
def SettlePlain(x: int) -> tuple[int, bool]:
    return min(x + 1, 3), False


def test_an_uncached_loop_body_stops_at_its_fixed_point(tmp_path):
    outs = []
    for task in (
        workflow.loop(SettlePlain, until="done", max_rounds=20)(x=0),
        workflow.loop(Settle, until="done", max_rounds=20)(x=0, token=Opaque()),
    ):
        with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
            result = sub(task)
        assert not result.errored, result.errors
        outs.append((result.outputs.x, result.outputs.rounds, result.outputs.stopped))
    assert outs[1] == outs[0]
    assert outs[0][2] == "cycle"


def test_the_same_uncacheable_task_submitted_twice_runs_twice(tmp_path):
    log = tmp_path / "log"
    task = Source(token=Opaque(), log=str(log))
    for _ in range(2):
        with Submitter(worker="debug", cache_root=tmp_path / "cache") as sub:
            assert sub(task).outputs.out == 5
    assert log.read_text().splitlines() == ["source", "source"]


def test_tasks_whose_code_reads_an_unhashable_global_compare_by_identity():
    task = same = UsesCV(x=1)
    assert task == same
    assert task != UsesCV(x=1)
    assert Echo(x=1) == Echo(x=1)
