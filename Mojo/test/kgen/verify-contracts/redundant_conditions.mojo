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


def main():
    var xs: List[Int] = [1, 2, 3]
    print(red_precondition(1, 2), red_implied(1, 2, 3), red_elif(1, 2))
    print(red_postcondition(1, 2), red_checked_before(xs, 1), red_loop(xs))
    print(keep_unrelated(1, 2), keep_changed(1, 2), red_no_wrap(1, 2))
    print(keep_overflow(1), keep_sometimes(xs), keep_constant(3))
