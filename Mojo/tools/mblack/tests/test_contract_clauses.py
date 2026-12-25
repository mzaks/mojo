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

"""Tests for the contract clauses of a function and the invariant of a struct.

These are contracts for static verification (see
Mojo/proposals/function-contracts.md): `requires` and `ensures` clauses after
a function's trailing `where` clauses, and `invariant` clauses after a
struct's, with a message after `else`.
"""

from tests.util import assert_mojo_format


def test_contract_on_one_line():
    source = "def get(xs: List[Int], i: Int) -> Int requires 0 <= i and i < len(xs): pass"
    expected = (
        "def get(xs: List[Int], i: Int) -> Int requires 0 <= i and i < len(xs):\n"
        "    pass\n"
    )
    assert_mojo_format(source, expected)


def test_contract_clauses_get_their_own_lines():
    source = (
        "def make(count: Int) -> List[Int] requires count >= 0"
        " ensures len(result) == count: pass"
    )
    expected = (
        "def make(count: Int) -> List[Int]\n"
        "    requires count >= 0\n"
        "    ensures len(result) == count:\n"
        "    pass\n"
    )
    assert_mojo_format(source, expected)


def test_contract_clauses_stay_on_their_lines():
    source = (
        "def make(count: Int) -> List[Int]\n"
        "    requires count >= 0\n"
        "    ensures len(result) == count:\n"
        "    pass\n"
    )
    assert_mojo_format(source, source)


def test_where_clauses_line_up_with_contract():
    source = (
        "struct S:\n"
        "    def pop(mut self) -> Self.T where conforms_to(Self.T, Movable)"
        " requires len(self) > 0 ensures len(self) == old(len(self)) - 1: pass"
    )
    expected = (
        "struct S:\n"
        "    def pop(mut self) -> Self.T\n"
        "        where conforms_to(Self.T, Movable)\n"
        "        requires len(self) > 0\n"
        "        ensures len(self) == old(len(self)) - 1:\n"
        "        pass\n"
    )
    assert_mojo_format(source, expected)


def test_contract_clauses_with_messages():
    source = (
        'def f(a: Int, b: Int) requires a >= 0 else "a must not be negative"'
        ' ensures b > a else "b must exceed a": pass'
    )
    expected = (
        "def f(a: Int, b: Int)\n"
        '    requires a >= 0 else "a must not be negative"\n'
        '    ensures b > a else "b must exceed a":\n'
        "    pass\n"
    )
    assert_mojo_format(source, expected)


def test_long_contract_clause_splits_inside_parentheses():
    source = (
        "def kernel(a: Pointer[Float32], n: Int32, k: Int32) requires k >= 0"
        " and a._extent() >= Int(k) * Int(n) and block_dim.x == tile_size"
        " and tile_size % WARP_SIZE == 0: pass"
    )
    expected = (
        "def kernel(a: Pointer[Float32], n: Int32, k: Int32)\n"
        "    requires (\n"
        "        k >= 0\n"
        "        and a._extent() >= Int(k) * Int(n)\n"
        "        and block_dim.x == tile_size\n"
        "        and tile_size % WARP_SIZE == 0\n"
        "    ):\n"
        "    pass\n"
    )
    assert_mojo_format(source, expected)


def test_contract_after_exploded_arguments():
    source = (
        "def copy(dst: UnsafePointer[Float32, MutAnyOrigin], src:"
        " UnsafePointer[Float32, ImmutAnyOrigin], n: Int) requires n >= 0: pass"
    )
    expected = (
        "def copy(\n"
        "    dst: UnsafePointer[Float32, MutAnyOrigin],\n"
        "    src: UnsafePointer[Float32, ImmutAnyOrigin],\n"
        "    n: Int,\n"
        ")\n"
        "    requires n >= 0:\n"
        "    pass\n"
    )
    assert_mojo_format(source, expected)


def test_trait_method_contract():
    source = (
        "trait Sized:\n"
        "    def __len__(self) -> Int ensures result >= 0: ...\n"
    )
    expected = (
        "trait Sized:\n"
        "    def __len__(self) -> Int ensures result >= 0:\n"
        "        ...\n"
    )
    assert_mojo_format(source, expected)


def test_clauses_that_read_as_effects():
    """`requires f(x)` is a clause, not the effects `requires` and `f(x)`."""
    source = (
        "def release(p: Int)\n"
        "    requires _allocated(p)\n"
        "    ensures not_allocated(p, after_the_call=True, and_for_good=True):\n"
        "    pass\n"
        "\n"
        "\n"
        "def holds(claim: Bool) requires claim:\n"
        "    pass\n"
        "\n"
        "\n"
        "def next():\n"
        "    pass\n"
    )
    assert_mojo_format(source, source)


def test_contract_keywords_are_names_elsewhere():
    source = (
        "def f(requires: Int) -> Int:\n"
        "    var ensures = requires + 1\n"
        "    return ensures\n"
    )
    assert_mojo_format(source, source)


def test_struct_invariant_on_one_line():
    source = "struct Counter invariant self.count >= 0:\n    var count: Int\n"
    assert_mojo_format(source, source)


def test_struct_invariant_clauses_get_their_own_lines():
    source = (
        "struct Counter[limit: Int](Copyable, Movable) where limit >= 0"
        " invariant 0 <= self.count invariant self.count <= limit:\n"
        "    var count: Int\n"
    )
    expected = (
        "struct Counter[limit: Int](Copyable, Movable)\n"
        "    where limit >= 0\n"
        "    invariant 0 <= self.count\n"
        "    invariant self.count <= limit:\n"
        "    var count: Int\n"
    )
    assert_mojo_format(source, expected)


def test_struct_invariant_after_exploded_conformances():
    source = (
        "struct Ring[T: Movable](\n"
        "    Copyable,\n"
        "    Movable,\n"
        "    Sized,\n"
        ")\n"
        "    invariant 0 <= self._len and self._len <= self._capacity\n"
        '    invariant self._capacity > 0 else "a ring is never empty":\n'
        "    var _len: Int\n"
        "    var _capacity: Int\n"
    )
    assert_mojo_format(source, source)


def test_invariant_is_a_name_elsewhere():
    source = "def f(invariant: Int) -> Int:\n    return invariant\n"
    assert_mojo_format(source, source)


def test_comment_line_between_clauses():
    source = (
        "def f(x: Int) -> Int\n"
        "    requires x > 0\n"
        "    # positive only\n"
        "    ensures result > 0:\n"
        "    return x\n"
    )
    assert_mojo_format(source, source)


def test_comment_line_before_first_clause():
    source = (
        "def f(x: Int) -> Int\n"
        "    # why it needs this\n"
        "    requires x > 0:\n"
        "    return x\n"
    )
    assert_mojo_format(source, source)


def test_trailing_comment_on_a_clause_keeps_its_line():
    # The header would fit on one line, but the comment belongs to its
    # clause.
    source = (
        "def g(x: Int) -> Int\n"
        "    requires x > 0  # trailing comment\n"
        "    ensures result > 0:\n"
        "    return x\n"
    )
    assert_mojo_format(source, source)


def test_comment_between_where_and_contract_clauses():
    source = (
        "def c[n: Int](x: Int) -> Int\n"
        "    where n > 0\n"
        "    # the contract\n"
        "    requires x > n:\n"
        "    return x\n"
    )
    assert_mojo_format(source, source)


def test_comment_line_between_struct_invariants():
    source = (
        "struct T[n: Int](\n"
        "    Copyable,\n"
        "    Movable,\n"
        ")\n"
        "    where n > 0\n"
        "    # bounded by n\n"
        "    invariant self.x < n:\n"
        "    var x: Int\n"
    )
    assert_mojo_format(source, source)


def test_blank_line_between_clauses_is_dropped():
    source = (
        "def e(x: Int) -> Int\n"
        "    requires x > 0\n"
        "\n"
        "    # a blank line before\n"
        "    ensures result > 0:\n"
        "    return x\n"
    )
    expected = (
        "def e(x: Int) -> Int\n"
        "    requires x > 0\n"
        "    # a blank line before\n"
        "    ensures result > 0:\n"
        "    return x\n"
    )
    assert_mojo_format(source, expected)


def test_comment_after_header_is_not_a_clause_comment():
    source = (
        "def f(x: Int) -> Int requires x > 0:\n"
        "    # the body\n"
        "    return x\n"
    )
    assert_mojo_format(source, source)
