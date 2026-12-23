"""Objects with no attributes to hash hash by what ``__reduce_ex__`` gives."""

import array
import collections
import copy
import dataclasses
import decimal
import re
import threading

import pytest

from pydra.utils import hash as hash_module
from pydra.utils.hash import hash_function


@pytest.mark.parametrize(
    "a, b",
    [
        (bytearray(b"a"), bytearray(b"b")),
        (bytearray(b"a"), b"a"),
        (memoryview(b"ab"), memoryview(b"ac")),
        (memoryview(array.array("i", [1])), memoryview(array.array("f", [0]))[:0]),
        (collections.deque([1]), collections.deque([2])),
        (collections.deque([1], maxlen=1), collections.deque([1], maxlen=2)),
        (array.array("i", [1]), array.array("i", [2])),
        (array.array("i", [1]), array.array("l", [1])),
        (decimal.Decimal(1), decimal.Decimal(2)),
        (re.compile("a"), re.compile("b")),
    ],
)
def test_distinct_values_hash_distinct(a, b):
    assert hash_function(a) != hash_function(b)
    assert hash_function(a) == hash_function(twin(a))


def twin(value):
    """An equal value that is not the same object"""
    if isinstance(value, memoryview):
        return memoryview(bytes(value)).cast(value.format, value.shape)
    return copy.copy(value)


def test_an_unreducible_object_is_refused():
    with pytest.raises(hash_module.UnhashableError, match="lock"):
        hash_function(threading.Lock())
    assert issubclass(hash_module.UnhashableError, TypeError)


@dataclasses.dataclass
class Point:
    x: int
    y: list


class Plain:
    def __init__(self):
        self.a = {"k": (1, 2.0)}


class Slotted:
    __slots__ = ("a",)

    def __init__(self):
        self.a = "s"


@pytest.mark.parametrize(
    "value, golden",
    [
        (Point(1, [2]), "9297197aefa3ba7acee4d44c1ad7c408"),
        (Plain(), "fe5e75c6519408e8938f196d14ba7eb9"),
        (Slotted(), "229a2f7d83e5be03a161cf1c9e830c3e"),
        (b"ab", "06d258b89f33a792b342516c8fbcad4a"),
    ],
)
def test_objects_that_hashed_by_content_keep_their_hash(value, golden):
    assert hash_function(value) == golden
