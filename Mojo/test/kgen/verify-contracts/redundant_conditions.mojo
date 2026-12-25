# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
# Conditions for `verify-contracts` with `redundant-conditions=report`: what
# is known where an `if` is reached decides it, or does not; see README.md.

from std.utils import Variant


# --- the condition marked REDUNDANT must be reported ---
def red_precondition(i: Int, n: Int) -> Int requires i < n:
    if i >= n:  # REDUNDANT
        return -1
    return i


def red_implied(i: Int, j: Int, n: Int) -> Int requires i < j requires j < n:
    if i >= n:  # REDUNDANT
        return -1
    return i


def red_elif(i: Int, n: Int) -> Int requires 0 <= i requires i < n:
    if i == 0:
        return 1
    elif i < 0:  # REDUNDANT
        return 2
    return 3


@no_inline
def distance(a: Int, b: Int) -> Int
    requires 0 <= a
    requires 0 <= b
    ensures result >= 0:
    return a - b if a > b else b - a


def red_postcondition(a: Int, b: Int) -> Int requires 0 <= a requires 0 <= b:
    var d = distance(a, b)
    if d < 0:  # REDUNDANT
        return 0
    return d


def red_checked_before(xs: List[Int], i: Int) -> Int:
    if i < 0 or i >= len(xs):
        return 0
    var x = xs[i]
    if i < len(xs):  # REDUNDANT
        x += 1
    return x


def red_loop(xs: List[Int]) -> Int:
    var total = 0
    var i = 0
    while i < len(xs):
        if i < 0:  # REDUNDANT
            return -1
        total += xs[i]
        i += 1
    return total


def red_no_wrap(i: Int, n: Int) -> Int requires i < n:
    if i + 1 > n:  # REDUNDANT: `i` is not the largest `Int`
        return -1
    return i


# --- nothing must be reported ---
def keep_unrelated(i: Int, n: Int) -> Int requires i < n:
    if i < 0:
        return -1
    return i


def keep_changed(var i: Int, n: Int) -> Int requires i < n:
    i += 1  # breaks what the clause said
    if i >= n:
        return -1
    return i


def keep_overflow(i: Int) -> Int requires i > 0:
    if i + 1 < 0:  # the largest `Int` wraps
        return -1
    return i


def keep_sometimes(xs: List[Int]) -> Int:
    var total = 0
    # Walked once per iteration, without the test that ends the loop: that
    # one never holds in what is walked, and must not be dropped.
    for k in range(4):
        if k < 2:
            total += k
    return total + len(xs)


def keep_constant(n: Int) -> Int:
    var i = 0
    while True:  # written as a constant
        i += 1
        if i > n:
            break
    return i


struct Recorder[origin: MutOrigin](Movable):
    """Appends to a list it holds a pointer to, also when it is destroyed."""

    var log: Pointer[List[Int], Self.origin]

    def __init__(out self, log: Pointer[List[Int], Self.origin]):
        self.log = log

    def record(self):
        self.log[].append(1)

    def __deinit__(deinit self):
        self.log[].append(2)


def keep_written_by_method() -> Int:
    var log = List[Int]()
    var r = Recorder(Pointer(to=log))
    r.record()  # writes `log`, which only the type of `r` names
    if len(log) == 0:
        return -1
    return len(log)


def keep_written_by_destructor() -> Int:
    var log = List[Int]()
    var r = Recorder(Pointer(to=log))
    _ = r^
    if len(log) == 0:
        return -1
    return len(log)


def add_through(log: Pointer[List[Int], MutAnyOrigin]):
    log[].append(1)


def keep_written_through_any_origin() -> Int:
    var log = List[Int]()
    add_through(Pointer(to=log))
    if len(log) == 0:
        return -1
    return len(log)


struct Moves(Movable):
    """Counts how often it is moved: a move gives another value."""

    var count: Int

    def __init__(out self):
        self.count = 0

    def __init__(out self, *, deinit move: Self):
        self.count = move.count + 1


def keep_counting_move() -> Int:
    var a = Moves()
    if a.count != 0:
        return 0
    var b = a^
    if b.count == 0:
        return -1
    return b.count


struct Counted[origin: MutOrigin](Movable):
    """Counts its moves in a variable it holds a pointer to."""

    var moves: Pointer[Int, Self.origin]

    @no_inline
    def __init__(out self, moves: Pointer[Int, Self.origin]):
        self.moves = moves

    def __init__(out self, *, deinit move: Self):
        self.moves = move.moves
        self.moves[] += 1


def keep_moved_into_optional() -> Int:
    var moves = 0
    var counted = Counted(Pointer(to=moves))
    moves = 0
    var held = Optional(counted^)  # known to the pass, but for the move
    if moves == 0:
        return -1
    _ = held^
    return moves


def keep_closure_called_by_library() -> Int:
    var calls = 0

    def make() {mut calls} -> Int:
        calls += 1
        return 5

    var v = Variant[Int, String](init_with=make)
    var before = calls
    v.set(init_with=make)
    if calls == before:
        return -1
    return calls


def main():
    var xs: List[Int] = [1, 2, 3]
    print(red_precondition(1, 2), red_implied(1, 2, 3), red_elif(1, 2))
    print(red_postcondition(1, 2), red_checked_before(xs, 1), red_loop(xs))
    print(keep_unrelated(1, 2), keep_changed(1, 2), red_no_wrap(1, 2))
    print(keep_overflow(1), keep_sometimes(xs), keep_constant(3))
    print(keep_written_by_method(), keep_written_by_destructor())
    print(keep_written_through_any_origin(), keep_counting_move())
    print(keep_moved_into_optional(), keep_closure_called_by_library())
