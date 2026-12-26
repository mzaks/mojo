# verify-contracts examples

Examples for the `verify-contracts` pass
(`Mojo/lib/Transforms/VerifyContracts.cpp`), which checks the `requires` and
`ensures` clauses of functions right after lifetime checking, before
elaboration and inlining. See `Mojo/proposals/modular-verification.md`, and
`Mojo/proposals/function-contracts.md` for the clauses.

## Running

`kgen --verify-contracts` parses the file (with the functions it calls),
runs the check pipeline (up to lifetime checking), runs the pass, and stops
before elaboration. Results are diagnostics with source locations. It needs
`z3` on `PATH` (or `z3-path=`).

```bash
./bazelw build //Mojo/tools/kgen:kgen //Mojo/stdlib/std:std
bazel-bin/Mojo/tools/kgen/kgen -I bazel-bin/Mojo/stdlib/std \
    Mojo/test/kgen/verify-contracts/straight_line.mojo \
    -elaborate --verify-contracts="verbose=true"
```

`tensors.mojo` and `kernels.mojo` import the `max` and `layout` packages:
build them and add them to the import path. `gemm_mma_cpasync.mojo` (with `packages=linalg,structured_kernels
invariant-retry=true`; it also calls the kernel's launcher, which is
verified only when something in the file uses it) and
`gemv_split_k.mojo` each launch a
kernel of `linalg`: it needs every kernel package on the import path and
`packages=linalg`, and is compiled too (`-elaborate` without
`--verify-contracts`), which checks its `comptime assert`s.
`matmul_dispatch.mojo` calls the GPU matmul dispatcher itself with static
N and K, so that with `packages=linalg` every launcher and kernel it
reaches for that shape is verified for the launched instantiation (run
on their own, the kernel files are verified only generically, with no
launch facts): one call reaches about 30 files of `linalg` and 666
obligations. It is a corpus driver, not an example of what is proven:
expect about 40 CPU minutes cold.

```bash
./bazelw build //max/kernels/src/layout:layout
bazel-bin/Mojo/tools/kgen/kgen -I bazel-bin/Mojo/stdlib/std \
    -I bazel-bin/max/mojo/max -I bazel-bin/max/kernels/src/layout \
    Mojo/test/kgen/verify-contracts/tensors.mojo \
    -elaborate --verify-contracts="verbose=true"
```

Functions from imported packages (the stdlib, `layout`, ...) are not
verified unless `include-stdlib=true`, or `packages=nn,linalg` for the
named top-level packages. Only what the file uses is in the module, so
to verify a package's own kernels, run each of its source files as the
main file (relative imports made absolute).

With `-lsp=no-dump` instead of `-elaborate`, it runs on the module the
language server checks. That parse is lazy: a stdlib function whose body
was not needed has no body there, and so no contracts, and calls to it are
not checked.

Options: `verbose=true` reports proven obligations as remarks,
`include-stdlib=true` also checks `std`, `packages=` the named imported
packages, `rlimit=` sets the solver's
deterministic resource limit of each query (default 100000000),
`generic-launched=true` also verifies launched generic kernels for every
value of their parameters, `generic-rlimit=` the limit of each such query
(default 10000000; see below), `houdini-rlimit=` the limit of each
loop-invariant candidate's query (default 1000000, at most a twentieth
of the query limit; a query over several candidates has the limit of each
of them; a candidate not decided within it is dropped),
`wall-seconds=` caps each z3
script (default 600: a safety net only, see below), `live-solver=false`
runs every script in a z3 process of its own instead of one process per
function kept alive between its scripts (below), `int-rlimit=` and
`range-rlimit=` are the limits of the integer retry's queries (defaults
1000000 and 300000), `check-division=true` reports integer divisions
by a value that may be 0, `check-conversions=narrowing` integer
conversions to a narrower type that may change the value and
`check-conversions=all` also those that may change the sign (below),
`type-invariants=true` takes a struct's invariant
to hold for every value of the struct, wherever it is kept (below),
`int-retry=false` turns off the integer retry
(below), `exact-retry=false` only its last step, the one with exact
products (on by default: on the matmul dispatch corpus with
`packages=linalg,layout` it is 44% of the solver time for 2 of 757
proofs, and `gemm_mma_cpasync.mojo` and `pointers.mojo` need it),
`nonlinear-rlimit=` the limit a query whose goal multiplies or
divides two unknowns is first asked with (default 10000000; then over the
integers, then with the full limit), `case-split=false` turns off case
splitting (below), `invariant-retry=true` asks a loop-invariant candidate
left undecided once more with four times its limit (a loop after
a large body can need it; off by default, since on kernels without
clauses it costs about half again as much), `dump-fn=NAME` prints that
function's IR as the pass reads it (to debug the pass), `dump-dir=` writes the
SMT-LIB scripts (the directory
is created; a script the same as one already run is neither run nor
written again), and `cache-dir=` sets where the solver's answers are
cached, by a hash of each script and the solver binary: by default
`mojo/verify-contracts` in the user's cache directory (`getconf
DARWIN_USER_CACHE_DIR` on macOS, `$XDG_CACHE_HOME` or `~/.cache`
elsewhere); `cache-dir=none` turns the cache off. A directory that cannot
be created (a sandbox) means no cache. Answers not used for 30 days are
removed, at most once a day.

Values are bit-vectors, as in the program, so wrap-around is modelled.
z3 decides few nonlinear bit-vector facts (`row * k + col < m * k` from
`row < m` and `col < k` is `unknown` after 13 s), so a query answered
`unknown` is asked again over the integers: each `w`-bit value is its
signed value, arithmetic wraps by `mod 2^w`, unsigned operations use the
unsigned value, division keeps SMT-LIB's results for a zero divisor, and
shifts, masks, extracts, extensions and concatenations by constants are
arithmetic; other bit operations become unknowns in range. The
translation is exact or weaker, so only its proofs are taken (the same
query: `unsat` in 0.15 s). A query with a product in its goal that is
still open is asked once more with exact products: the wrapping is what
keeps the solver from `(i * 16 + w) * n + col < k * n`, which takes a
bound on the row first. For each product of two unknowns, and each sum
over one, it is first asked whether its exact value is in range under
the query's assumptions (at most 16 terms: those the goal depends on,
and the products of plain terms, an extent's `k * n`; a question that
queries with the same assumptions share is asked once); then the query
is asked with the terms that are in range defined without `mod 2^w`, in
each case of the finite-domain unknowns. That is the same query: where
the assumptions hold, those terms have their exact values. Both steps
have work limits (`range-rlimit`, and 5000000 units), not time limits.
`int-translate-file=F` writes the translation
of the SMT-LIB file `F` to `F.int.smt2` and does nothing else (for
testing).

Functions are verified in parallel, and their scripts are the same from run
to run, so with the cache a function whose encoding did not change costs
no solver time. Changing a callee's contract changes its callers' scripts,
so they are verified again.

The answers are not always the same from run to run, though the scripts
are: z3 (4.16.0) does not do the same work each time on a query of the
integer retry (its nonlinear solver; `smt.arith.nl.nra=false` or
`nlsat.reorder=false` makes the work the same, and loses the proofs), so
one close to its limit is decided in one run and left open in another.
Of the 2611 scripts of the matmul dispatch corpus
(`packages=linalg,layout`), each run three times, 17 gave different
answers, all of the integer retry (15 asking whether a product is in
range, 2 of its first step) and none over bit-vectors. A proof is one in
whichever run it is found, so nothing reported proven is wrong; but the
number proven can differ by one or two between runs that start with an
empty cache (the precondition of `gemv_kernel` at `gemv.mojo:4604` is
proven in some), and an open warning can read "cannot prove" in one and
"was not decided within the solver limits" in another. With the cache a
machine keeps the answer it got first.

An unproven precondition is a warning at the call, with a note at the clause:

```text
straight_line.mojo:78:14: warning: cannot prove the precondition of 'List.__getitem__'
    return xs[i]  # nothing is known about `i`
             ^
list.mojo:1610:18: note: precondition declared here
        requires _index_in_bounds(idx, len(self)):
                 ^
```

The second note gives the clause's operands, under the callee's names for
them, in one case that breaks it: the values the solver found, which need
not be the simplest ones. It is a case the encoding allows; where the
verifier knows less than the code establishes (a loop it found no invariant
for), the program may never reach it.

```text
straight_line.mojo:166:14: note: it does not hold with len(self) = 1, idx = -9223372036854775808
```

For each precondition it does not prove, the pass also asks whether the
clause can hold there at all. If no case that reaches the call meets it,
the warning says so instead: the call is wrong however it is reached, not
merely unproven.

```text
straight_line.mojo:260:14: warning: the precondition of 'List.__getitem__' cannot hold here
    return xs[7]  # the list has three elements
             ^
straight_line.mojo:260:14: note: with len(self) = 3
```

It is a warning and not an error because a test that an out-of-bounds index
aborts makes such a call on purpose (`test_bitset.mojo` has four). Other
obligations are reported the same way ("never true here: that the divisor
is not 0"). Each of the two questions gets at most 5M units of solver work.

To compare a file against its expected results (every call in a `bad_*`
function warned about, none in an `ok_*` one; in `traits.mojo`, also every
`Bad*` struct):

```bash
f=Mojo/test/kgen/verify-contracts/straight_line.mojo
bazel-bin/Mojo/tools/kgen/kgen -I bazel-bin/Mojo/stdlib/std $f -elaborate \
    --verify-contracts 2>&1 | grep "warning:" |
  grep -oE "^[^ ]*$(basename $f):[0-9]+" |
  cut -d: -f2 | while read l; do
    awk -v L=$l 'NR<=L && /^(def|struct) /{n=$2} NR==L{print n}' $f |
      cut -d'(' -f1 | cut -d'[' -f1
  done | sort -u
```

The output must be exactly the `bad_*` functions (and `Bad*` structs).

## What is checked

- A function's own preconditions are assumed at its entry.
- At every call to a function with preconditions, they are obligations,
  instantiated with the call's arguments. `xs[i]` is such a call: `List`'s
  `__getitem__(idx: Int)` states `_index_in_bounds(idx, len(self))`, a
  helper whose postcondition says it is `0 <= idx and idx < len(self)`.
  The stdlib's collections, strings and `BitSet` state their indices with
  it, and positions to insert at with `_position_in_bounds` (`<=`).
- After `assert_true(c)`, `assert_false(c)`, `assert_equal(a, b)` and
  `assert_not_equal(a, b)` from `std.testing`, what they checked holds
  where they did not raise: for `Bool` conditions, and for `Int`, `Bool`
  and integer scalar operands (a type's own `__eq__` is not equality of
  its value). For a struct whose `__eq__` has a postcondition,
  `assert_equal(a, b)` gives that postcondition with the result `True`:
  equal lists are as long (`ok_after_assert_equal_lists`).
- Integer conversions (`Int(n)` of a `UInt8`, `UInt8(i)`) extend by the
  source's signedness or truncate.
- Integer and Boolean operators are bit-vector and Boolean operations, and
  `len(x)` is an uninterpreted function of `x`'s value (assumed
  non-negative).
- Local variables are followed through `var` declarations, stores and loads,
  `ref` locals to what they refer to, and fields of known structs.
- A call changes only what it can write: memory reachable through its `mut`
  references is unknown after it (`bad_after_mut_call`), and memory passed by
  immutable reference is kept (`ok_after_imm_call`). Its results are unknown.
  A move (`var p = q^`) keeps the value and its fields (`ok_deque_moved`).
  Not where a move constructor is written out, in the struct, in one of its
  fields or in the element type of an `Array` or a tuple: it may give
  another value (`keep_counting_move`). Those of the standard library are
  assumed to keep it.
  A callee whose body stores only to some fields of a `mut` argument, or
  passes it on to callees that do, changes only those fields; one that
  writes only through pointers it took from the argument (a lookup in a
  dictionary's table) leaves it a new value as long as before
  (`ok_dict_lookup_keeps_length`).
- A loop writes what it stores to and passes by `mut` reference, except a
  value it destroys: its destructor runs on a path that leaves the loop
  (a raise), or after the value's last use (`ok_fields_after_raising_loop`).
- Iterating a `List`, `Span`, `Array` or `Deque` (`for x in xs`, and
  `for i, x in enumerate(xs)`), or consuming a `List` or `Array`
  (`for x in xs^`, `for x in [1, 2, 3]`), yields exactly `len(xs)` times:
  the iterator holds a cursor and the length it started with, and
  `enumerate`'s count is the cursor (plus `start`). It yields element
  `cursor` of the collection: a reference to its place when borrowing, its
  value when consuming. The elements `enumerate` yields are unknown.
  Iterating a `Deque`, `List`, `Span` or `Array` backwards (`reversed(xs)`,
  `xs.__reversed__()`) yields `len(xs)` times (`ok_deque_reversed`,
  `ok_reversed_with_counter`); the pass counts what such an iterator has
  yielded in a field of its own, since the iterator's `index` counts down.
- Iterating a `LinkedList` (`for x in l`, `l.__reversed__()`,
  `enumerate(l)`, and consuming it with `for x in l^`) yields exactly
  `len(l)` times, element `cursor` (from the end when reversed), as
  `l.get_nth(i)` reads it. The borrowing iterator follows the nodes until
  there are none, so this assumes the nodes are as many as the list's
  size, which its methods keep.
- Iterating a `Dict` (`for k in d`, `d.keys()`, `d.values()`,
  `d.items()`, and `reversed` of `d` or of its values or items) yields
  exactly `len(d)` times: its iterators count the entries they have seen,
  skipping removed ones, in either direction. The keys and values are
  unknown. `List(it)` of such an iterator (or of a list's) is as long as
  the iterator has entries left. Consuming a `Dict` (`for k in d^`) is
  not modelled.
- Control flow: `if` (with `elif`), `return`, `try`, and loops (`for` over
  `reversed(range(n))`, `reversed(range(start, end))`, `range(n)` and
  `range(start, end)`, `while`, `break`). `range` iteration follows the
  stdlib's definition. At each loop head, what the loop may write is unknown,
  bound by invariants found with Houdini over small templates: bounds
  against 0, against the values before the loop and lengths, and between the
  loop's variables, and for a list the loop changes, that its length plus or
  minus a loop variable keeps its value on entry (`len(xs) + i` when each
  step pops once), and for a counter the body steps beside an iteration's
  cursor (`i += 1` in `for x in xs`, or in `for j in range(n)`), that it
  equals the cursor or adds up with it to what the two were on entry
  (`ok_iterate_with_counter`, `ok_counter_down`,
  `ok_linked_list_counter`). Only variables the loop's conditions depend on are
  considered. The invariants hold only where the loop is reached. The
  candidates are decided by models: one query asks whether all the candidates
  standing hold (on entry; then, at each end of the body, under the candidates
  assumed at the loop head), and a model of its failure drops every candidate
  false in it, until a round drops none. A handful of queries so decide
  hundreds of candidates, where asking each alone cost a search for a model
  of the whole function per candidate that fails (a test with many `List`
  calls: 46 s to 13 s of solver time). A query the solver cannot decide falls
  back to asking the candidates one by one.

- Postconditions: a function's own clauses on `out` and `mut` arguments are
  proven where it returns, with `old(...)` evaluated at its entry, and a
  callee's are assumed after the call (only where it did not raise). An
  unproven one is reported at the `return` statement (at the `def` where
  the function ends without one), with a note at the clause.
- Struct invariants: a struct's `invariant` clauses hold for each argument
  of the struct's type, of its methods and of any other function. They
  are assumed where a function starts (unless it initializes the
  argument, `out`), proven where a function that initializes or changes
  it (`out`, `mut`) returns, and so assumed after a call to such a
  function. Callers do not prove them. A function outside the struct
  states them through the struct's `__invariant__(self) -> Bool`, the
  method the parser synthesizes from the clauses (which the package of
  the struct carries, so `List`'s invariant reaches `ok_rows`, and which
  a struct may define by hand); the pass evaluates its body in the
  clause. A loop that writes elements of a list argument assumes the
  invariant of the list again where the loop starts (`ok_rows`). Limits:
  a memory clause of the invariant (`_initialized` of the list's
  storage) is only checked where the struct's own methods return, since
  the pass reads such clauses from clause bodies, not from the
  predicate's; and a function outside the struct that returns one of its
  values does not prove the invariant of its result (the struct's own
  methods do), so a caller does not assume it (`invariants.mojo`).
- Invariants as facts of the type (`type-invariants=true`, off by default;
  `type_invariants.mojo`): without it, the invariant is known only of
  arguments and of what a constructor or a `mut` method returned, so a
  `Nat` read from a `List[Nat]` or from a field of another struct is any
  `Int` in a wrapper. With it, a function that is not a method of the
  struct assumes the invariant of a value where it takes a field of it and
  where a call returns a reference to one (`ns[0]`). What makes that sound
  is the other half (`invariant_updates.mojo`): where such a function
  writes into a struct with an invariant (a field of it, a field replaced
  whole, a `mut` method called on a field), the value is open. The
  invariant of an open value is not assumed, and must hold again before
  anything can see the value: a call that is given it or what it is a
  part of, or that may read the memory it is in (for a value a pointer
  may refer to); a copy of it; a read through another reference that may
  be to the same element; leaving the function. It is reported at the
  last write before that ("cannot prove that the invariant of 'Bounds'
  holds after this write"). So an update in several steps is checked once, after its
  last step (`b.lo = 10; b.hi = 20`), and a value handed on between the
  steps is reported (`bad_used_between`). A part of an open value is a
  value of its own: `nb.lo` may be given to a call while `nb` is open.
  The steps may be in different branches: a value stays open through an
  `if` and where its arms join if each arm leaves it open
  (`ok_both_arms`; an arm that opens a value the other does not must
  close it itself, `bad_arm_leaves_broken`), and through a loop that
  does not see it (`ok_across_loop`). A value an iteration of a loop
  opens must be closed where the iteration ends, since the next one
  starts with it intact (`bad_iteration_leaves_broken`). The struct's
  own methods may break the invariant until they return, as before.
  An element behind a raw pointer is such a value too (memory behind
  pointers, below): `if p[].hi >= 0: p[].lo = 0` keeps `lo <= hi`, as does
  a method called on `p[]` under that guard, and a write between the
  guard and the write through a pointer that may be the same is reported.
  On the standard library's tests it proves nothing more and costs
  0 to 8% more solver time; `test_deque` gets nine more warnings, where
  it sets the deque's private fields.
- Memory behind pointers (`pointer_memory.mojo`): the element `p[i]`
  holds a value, so two reads with nothing written between agree
  (`if 0 <= p[] < len(xs): xs[p[]]`), a written value is read back, and a
  write of one field keeps the element's others. The memory has a version
  on each path. A write through `p[i]` starts a version in which that
  element holds what was written, the elements of the same pointer that
  were read before keep their values unless their index is the written
  one (they are whole elements apart), and nothing else is known. Every
  other operation that may write memory a pointer can reach starts a
  version in which nothing is known (where paths join, an element holds
  what the path that was taken left there, `ok_join_written`):
  - a store or a copy to anything but a local variable whose address is
    never let out (it is given to no call that could keep it or turn it
    into a pointer: `var x; p = Pointer(to=x)` makes `x` one that a
    pointer may read);
  - a call that is given a reference it writes through, unless to such a
    local; a call whose body, or one it calls, stores through a pointer or
    does something not known to leave memory alone (an external call, an
    intrinsic, an atomic); a call through a trait whose implementation is
    not known; a closure;
  - a loop that contains one of these, where it starts.
  Two addresses are the same when their terms are: the pointer, the index
  and the element type. Of two that differ nothing is assumed, neither
  that they are apart nor that they overlap, so a write through `q[]`
  forgets `p[]` (`bad_other_pointer`), whatever their types
  (`bad_other_type`). What is taken on trust: the contract checks return
  or abort (a function split for its checks is read as its body), and
  `index(i)` of an `Indexer` writes nothing. Limits: a
  pointer method that writes (`unsafe_write`, `store`) does not say what
  it wrote; an element is not followed through a pointer moved by `p + k`
  (another term than `p[unsafe_offset=k]`); invariants of loops say
  nothing of such memory. Costs 1 to 7% of the verification of the
  standard library's tests, whose results it does not change.
- Quantifiers (`all([... for i in range(lo, hi)])`) are proven for an
  arbitrary index and assumed as real quantifiers.
- List elements: `xs[i]` reads `elem(xs, i)`; writing it keeps the length
  and the other elements. `_same_elements(a._data, b._data, n)` says the
  first `n` elements of two lists are equal, which is how `List.append`,
  `pop` and `_realloc` state what they keep; `_elements_kept(xs, n)` says
  the same of a collection without a pointer to its elements
  (`LinkedList.append`). `_element_is(xs, i, v)` says element `i` is `v`:
  `List.append` and `LinkedList.append` state the element they add, so
  an appended row is known where it is read back (`xs[0][1]` after
  `xs.append(row^)`: the row's length is `row`'s). An element of a struct
  type whose field is written (`ws[0].lo = 0`) keeps its other fields and
  has the written one, where it is read again at the same index
  (`ok_element_field_kept`, `ok_element_field_read_back`); at another
  index term nothing is known of the fields.
- Loop invariants also bound the lengths of lists a loop appends to. A
  loop over a `range` with constant bounds and step and at most 16
  iterations that changes a variable from outside it (`for i in range(2):
  ... xs.append(row^)`) is walked once per iteration instead, like a
  `comptime for` over a constant, so that each appended element, and each
  key inserted, is known. A loop that appends lists to a list is walked so
  only up to 8 iterations (`bad_many_rows_built_in_loop`): every query after
  it pays for what each append keeps. A loop that only advances its iterator
  keeps the length the iterator started with.
- Generic code is verified once, for every value of its parameters.
  `comptime for` is a loop over an arbitrary iteration, `comptime if` joins
  its arms, and parameter expressions are evaluated where they are
  integer or Boolean operators (`n >= 0` on a parameter `n` is `n >= 0`);
  anything else about a parameter is unknown. A function's own `where`
  constraints on its parameters (`def f[n: Int](...) where n < 8`) hold
  in its body, since the compiler rejects any instantiation that breaks
  them; a `comptime for k in range(n)` has `0 <= k < n`.

- `List` states its lengths: its constructors (empty, `capacity=`,
  `length=`, literals, `copy=`) and `append`, `pop`, `insert`, `clear`,
  `extend`, `reverse` and `resize`; element access (`xs[i]`, `xs[0]`, and
  the unchecked `unsafe_get` and `unsafe_set`), `pop(i)` and
  `insert(i, ...)` state their index bounds.

- `Span` and contiguous slices: `Span(list=)` is as long as the list,
  `span[i]` requires `i` in range, and `xs[a:b]` (on a list or a span)
  requires `0 <= a <= b <= len(xs)` and has length `b - a`, with absent
  bounds meaning 0 and `len(xs)`. The pass models `Optional` (its
  constructors, `or_else`, `__bool__`) to read the bounds, and `value()`
  as a reference to the value it holds (`ok_optional_list`). `List(span)`
  copies a span and is as long as it. `Span(unsafe_ptr=p, length=n)` has
  `n` elements (a builtin constructor, modelled by the pass), and the
  implicit cast of a span to one over an immutable origin is the same
  span (`ok_length_through_imm`). `Span` states its invariant: its
  `_len` is not negative and at most the extent of its `_data`. It is
  proven where the constructors from a list, an array, nothing and
  another span return, and assumed of every span a function is given
  (through `Span.__invariant__`, like any struct's), so that two spans'
  lengths add without wrapping (`ok_total_length`;
  `bad_length_plus_unbounded` adds an unbounded integer). The builtin
  constructor from a pointer and a length is trusted, and a span a call
  returns is not assumed to satisfy it (the callee's postcondition says
  what it does). A span's `_len` field and
  its `len` are the same value. A write
  through a span of a list (`s[0] = 9`) writes an element of the list,
  whose length is kept (`ok_write_through_span`): a store through a
  reference the pass does not track, whose origin names a variable of
  another type than the reference's, is a write to a part of it.
- Strided slices (`xs[a:b:c]`, `xs[::-1]`) copy into a new list whose
  length is that of `range(*slice.indices(len(xs)))`: bounds are
  normalized as `indices` does (negative ones count from the end, out of
  range ones are clamped) and a zero step selects nothing. The stdlib
  states this through two small helpers, `_normalize_bound` and
  `_strided_count`, whose bodies the pass verifies against their
  contracts (`include-stdlib=true`). Integer `//` and `%` round towards
  negative infinity, as Mojo defines them, and are 0 for a zero divisor
  (what `SIMD` computes; undocumented). With `check-division=true` each
  `//`, `%`, `divmod`, `ceildiv` and `uutils` helper whose divisor is not
  a nonzero literal is an obligation ("that the divisor is not 0").

- Integer conversions (`Int32(n)`, `UInt(n)`, `Int(u)`) are what integer
  `cast` computes: the value is extended by the signedness of its type, or
  truncated, and its bits are read by the new signedness. No contract says
  that the number survives, so a product of two sizes converted to a
  32-bit index wraps unnoticed. With `check-conversions=narrowing` each
  conversion to a narrower type is an obligation ("that this conversion to
  a signed 32-bit integer keeps the value"); with `check-conversions=all`
  also each one that may change the sign (a signed value to an unsigned
  type, an unsigned one to the signed type of its width). A widening that
  holds every value is none. A conversion to a type that a parameter of
  the function gives (`Scalar[dtype](n)`, also through an alias:
  `comptime idx_type = ...`) is checked for each instantiation the module
  calls: the function has one obligation, open in itself, and each call
  that fixes the type looks up the answer for that type (proven for every
  value of the other parameters, or a type that holds every value), and
  only where that is open the instantiation is verified for its
  conversions. The warning is in the function, with a note at each call
  it is not proven for; a function no call gives the type is reported as
  not checked. The index type of a `layout` tensor
  (`_get_index_type[LayoutType](address_space)`) is evaluated where its
  arguments decide it (32-bit in shared and constant memory and for a
  static layout of fewer than 2^31 elements, else 64-bit); where they do
  not, the conversion is checked for 32 bits and the note says so. A type
  is never read out of an expression that is still to be evaluated.
  An instantiation verified this way knows what its layout says: the rank
  of a concrete `Layout` (the number of its modes), each static mode's
  size and stride (`ShapeTypes[k].value()`, also for a `k` that is not a
  constant: one of the static sizes), and, from the bounds clause on the
  function's own indices (`_indices_in_bounds(*indices)`), that each index
  is within its dimension. So an index into a tensor of known size fits
  its 32-bit index type (`dst[tid]`, `t.dim[0]()`). A call from a function
  that is itself generic in the type is no instantiation: the callers of
  that function are. Still reported: a tile's coordinates and shape (the
  contract of `tile` bounds the tile, not the product with its size), and
  what a layout only known at run time gives. `conversions.mojo` has the
  cases; `tensors.mojo` with `packages=layout` the calls into `layout`.
  `ord` of a literal is its code point (a constant); `ord` of any string is
  a code point (its `ensures`: at most 0x10FFFF). On the matmul dispatch corpus
  with `narrowing` the option adds 869 obligations to 1197, of which 375
  are proven, for about 10% more CPU time: the open ones are mostly sizes
  passed to 32-bit interfaces (`Int32(m)` to BLAS, `UInt32(M)` in a
  launch), which hold only for sizes no contract bounds; 16 are to a type
  computed at compile time that is not evaluated (`FastUInt`) and
  reported as not checked. With `packages=linalg,layout` (2234
  obligations, about a quarter more CPU time than before the check per
  instantiation) the bound of the masked copy in `tile_io.mojo`
  (`Scalar[idx_type](rows * stride)` in `copy_bounded`) is reported for
  the instantiations the kernels call.

- `Array`: `len(a)` is the size parameter in `a`'s type (a number, or a
  parameter such as `n` in generic code), not negative (the struct
  asserts it), `a[i]` requires `i` in range, and
  `Span(array=)` is as long as the array. A callee's contract that names its
  parameters (`array.length`, `Self.size`) sees the values the call binds.

- `BitSet`: `set`, `clear`, `toggle` and `test` require `0 <= idx < size`.
- `Deque`: `d[i]` requires `i` in range; constructors, `append`,
  `appendleft`, `pop`, `popleft`, `insert`, `remove`, `extend`,
  `extendleft`, `clear`, `reverse` and `rotate` state lengths. A bounded
  deque (`maxlen=`) evicts when full, so these clauses go through its
  `_maxlen`, which constructors state and mutators keep.
- `match` and `if case` (`matches.mojo`): the cases are walked in order,
  each from the paths the one before left for it, and the paths that leave
  the match are joined, as the arms of an `if` are. What is known before a
  match holds after it, and a value set in its cases is one of those
  (`ok_set_in_cases`). The tests of a pattern are ordinary code to the
  pass; what a pattern binds out of an enum's payload is not known.
- `Optional`: `value()` and `take()` require a value to be held
  (`optionals.mojo`). The pass follows whether one is: constructors
  (`Optional(x)`, `Optional[T]()`, `None`, `init_with=`), `copy()`,
  `copied()`, `take()` (empty afterwards), `o^.map(f)` (held exactly when
  `o` was), and the checks `if o`, `not o`, `o is None`, `o is not None`,
  `o == None`, `assert_true(o)` and `assert_false(o)`. A function returning
  an `Optional` states when it holds a value in an `ensures` on `result`
  (`LinkedList.maybe_pop()`: when the list was not empty;
  `Codepoint.from_u32(c)`: when `c` is a scalar value). A closure handed to
  `init_with=` or `map` is not walked there (it is verified on its own);
  what it captures mutably is unknown after the call. Not followed:
  `and_then(f)` (its result is `f`'s) and the `Optional` in
  `Iterator.bounds()[1]`.
- `LinkedList`: `get_nth(i)`, `pop(i)`, `maybe_pop(i)` and `insert(i, ...)`
  require their index in range; constructors, `append`, `prepend`, `pop`,
  `insert`, `extend`, `clear` and `reverse` state lengths. Indices are generic
  (`I: Indexer`): `index(i)` is `i` for an `Int` and the literal's value
  for an `IntLiteral`.
- `Dict` states its lengths and which keys it holds (`_has_key(d, k)`,
  stated, not proven, as `_same_elements` is): empty constructors are
  empty (and hold no key: a key held means a length above 0), literals at
  most as long as their elements (repeats collapse), copies as long as the
  original, `d[k] = v` and `setdefault` one longer unless the key was
  held, and then hold it, `pop` one shorter (where it did not raise) and
  `pop(k, default)` one shorter if the key was held, and then do not hold
  it; each keeps the other keys (`_other_keys_kept`), and `k in d` is
  whether the key is held (`ok_dict_keys_counted`,
  `ok_dict_contains_after_set`). `Set` states only lengths: `add` at least
  1 and at most one longer, `remove` one shorter, `discard` at most one
  shorter, and `clear` empty. Keys and values are not indexed.
- Strings: `s.byte_length()` of a `String` or `StringSlice` is `len` of its
  value, and of a literal the literal's length. `s[byte=i]` requires `i`
  in range, `s[byte=a:b]` requires `0 <= a <= b <= s.byte_length()` and has
  `b - a` bytes, `as_bytes()` is as long as the string, `s += t` adds
  `t.byte_length()`, and `String()`, `String(literal)` and the
  `StringSlice` constructors state their lengths; `count_codepoints()` is
  not negative, and `split(sep)` gives at least one part. That `s[byte=i]`
  must also fall on a codepoint boundary is not stated.
- Nested collections (`xs[i][j]`, `xs[i].append(v)`, `l.get_nth(i).get_nth(j)`):
  a reference to an element is a place whose value is the element; writing it
  (directly, through a field, or by a call that takes it `mut`) writes the
  element back into the collection, which keeps its length. A list or array
  literal's elements are the values it is given. A call given an interior origin
  (`xs["element"]`) may change the collection's elements but not its length.
- `x.copy()` (the `Copyable` default, `Self(copy=self)`) states what the
  struct's copy constructor states: a copied list, deque, linked list or
  dictionary is as long as the original.
- Element access through `ref self` (`List`, `Deque` and `Array`
  `__getitem__`, `LinkedList.get_nth`) keeps the collection: it reads an
  element and does not write the collection, although its origin may be
  mutable.

- Traits: a trait method's `requires` and `ensures` clauses (on a required
  method, `...`, as on a default) are its contract. A generic call (`t.get(i)` on a
  `T: Counter`) is held to the trait's precondition and assumes its
  postcondition, and so is a call of an inherited default through a
  struct (`f.pick(i)`). Every implementation is checked against the trait:
  the trait's precondition must imply the implementation's own, and the
  implementation must establish the trait's postcondition where it
  returns (with the trait's other methods on `Self` being the struct's
  own, and their own clauses). A trait method that only reads its
  arguments and returns an integer or a Boolean (`count()`) is a function
  of their values, one per method and type: calls on unchanged arguments
  agree, the same assumption as for `len(x)`. Implementations in the
  stdlib, and of structs with parameters, are not linked this way.
- `Sized.__len__` states `result >= 0`, so a generic `x.__len__()` is not
  negative, and it is `len(x)`: the same uninterpreted function. Every
  `Sized` struct outside the stdlib is checked against it (a `__len__`
  that returns an `Int` field as it is does not prove); the stdlib's own
  implementations only with `include-stdlib=true`.
- `Iterator.bounds()` states `lower >= 0` and, with an upper bound,
  `lower <= upper`; `Iterator.nth(n)` requires `n >= 0`. A tuple literal
  (`(n, None)`) is modelled field by field, and a value a modelled
  constructor built keeps its fields when it is moved (returned, stored).
  Nothing is stated about when `__next__` raises: `bounds()` is only a
  hint.
- `TileTensor` (from MAX's `layout` package): `t[i]` (rank 1), `t[i, j]`
  and writes `t[i, ...] = v` require each index in `[0, dim[k])`.
  `dim[k]()` is the layout's static size where its shape says
  `ComptimeInt[n]`, and otherwise one non-negative unknown per tensor and
  dimension. Tuple coordinates and nested layouts are not checked.
- `t.tile[*sizes](*coords)` requires the whole tile inside the tensor
  (tiles are not clipped): `0 <= c < dim // size` per dimension. The
  tile's dimensions are its static sizes. `t.vectorize[*sizes]()`
  requires every dimension a multiple of its size (the view has
  `ceildiv(dim, size)` vectors, so the last one would reach past the
  tensor), and the view's `dim[k]()` is `ceildiv(dim[k], size)` of its
  parent. `t.load[width](coord)` and `t.store[width](coord, v)` require
  every integer coordinate in `[0, dim)` and, for a width above one, the
  last at most `dim - width` with a static stride of 1 (`j + 4 <= dim`
  does not prove it: the sum wraps for a large `j`; `j <= dim - 4` does).
  `Coord(i, j)`, `Coord(Idx[3], j)` and a tuple `(i, j)` are modelled
  element by element. A nested layout, a coordinate of another rank and a
  vectorized view are not checked. `tile` with `Coord` coordinates
  (`tile[2, 4](Coord(i, j))`, `tile(coord[2, 4], Coord(i, j))`, also
  with a runtime shape) and `tile_with_offset` have the same contract as
  `tile[2, 4](i, j)`. `t.distribute[thread_layout](tid)` needs no
  contract: each thread starts at `(tid // stride) % threads`, in
  `[0, threads)`, and gets `dim // threads` elements `threads` apart, so
  its view stays within the tensor for any `tid` (a swizzle, which remaps
  the offset, is assumed to as well). The view's `dim[k]()` is
  `dim[k] // threads[k]` of its parent, also when the thread layout's
  sizes are parameters (`row_major[TM, TN]()`), and so is that of the
  view `distribute_with_offset` returns first in its tuple.
  `t.num_elements()` is the product of `t`'s dimensions, for a generic
  layout by the rank a `comptime assert t.rank == r` states (r up to 4);
  `t.to_device_buffer(ctx)` states that the buffer holds
  `t.num_elements()` elements, and a mutable tensor converted to an
  immutable one is the same tensor. `GemmShape.get(c, a, b)` states
  `M`, `N` and `K` as `c`'s and `a`'s dimensions.
- GPU kernels: `thread_idx`, `block_idx`, `block_dim` and `grid_dim` are
  one value per axis in a function, with the launch limits every
  supported GPU has (assumptions): `0 <= thread_idx < block_dim <= 1024`
  and `0 <= block_idx < grid_dim < 2^31`; `global_idx` is
  `block_idx * block_dim + thread_idx`; `lane_id()` is in `[0, 64)`
  (warps have 32 or 64 lanes). `ufloordiv` and `uceildiv` are bounded
  unsigned divisions (`udivmod_unchecked` requires `b > 0`: by 0 it is
  undefined);
  `warp.broadcast(x)` and the
  unmasked `shuffle_idx/up/down/xor` are `x` as some thread of the same
  block computes it: `x`'s term with thread ids, `lane_id`, arguments and
  bounded quotients renamed to fresh copies (with their facts), so a
  bound every thread has holds for it, but it is not this thread's `x`;
  if `x` depends on a load or an unknown result, it is an unknown. The compilation target is modelled as `std.sys.info`
  describes it: at most one of NVIDIA's, AMD's (RDNA among them) and
  Apple's GPU triples, and the build's accelerator, if any, of one
  vendor; `is_gpu()`, `has_*_accelerator()` and `WARP_SIZE` (32 or 64 on
  a GPU, 0 on a host without an accelerator, the accelerator's otherwise)
  follow. `comptime assert c` is assumed from there on (the compiler
  checks it wherever the code is compiled), unless `c` is nonlinear
  (products of parameters; assuming those made every query slow), as
  are a function's `where` constraints, so a function that states
  `is_gpu()` knows `WARP_SIZE`. A kernel's top-level `comptime assert`s
  that name the target are its hardware contract: at each launch they
  must hold for the build's accelerator
  (assumptions: a kernel is compiled for the accelerator the build names,
  `--target-accelerator`, and the launcher runs on the host), which the
  launcher states with `comptime if has_nvidia_gpu_accelerator():` and the
  like; `has_accelerator()` is not enough (an accelerator name the stdlib
  does not recognize has no known GPU triple). Kernels are verified like any
  function, on the host, before they are compiled for a GPU.
- A kernel states the launch it relies on as `requires` clauses
  (`grid_dim.y <= Int(c.dim[0]()) // 16`, `block_dim.x == 256`), which are
  assumed in its body. At a launch,
  `ctx.enqueue_function[kernel](args..., grid_dim=g, block_dim=b)`, they
  are obligations, with the kernel's arguments the launch's and its
  `grid_dim` and `block_dim` the launch's `Dim`s (from `Int`s, literals
  or tuples; an omitted axis is 1). Other GPU ids in a clause are unknown
  at the launch. A kernel compiled first and launched as
  `ctx.enqueue_function(ctx.compile_function[kernel](), args..., ...)`
  is checked the same way, and so is one launched with `host_arg=` (the
  host arguments are the kernel's last arguments). Kernels launched as
  closures (no arguments, so no clauses) or as precompiled external
  functions are not checked.
- A generic kernel that is launched (`enqueue_function[kernel[8]](...)`) is
  verified for each distinct launch, its parameters bound to the launch's, not
  for every value of them: a proof for every `BM` and `BN` is nonlinear and slow
  (the custom-ops tiled matmul: 10 s, against 0.12 s for its launched sizes). A
  parameter that the launch passes from its own function's parameters
  (`kernel[dtype, N]` in a launcher generic over them) is followed to the calls
  of that function that give it (`launch[DType.float32, 8](...)`), up to three
  calls out; where no call gives it, it stays unknown, so the check holds for
  every value of it. An obligation proven in all of them is reported as proven
  for the launched instantiations (and counted apart in the summary); otherwise
  the warning has a note at each launch where it is not proven (and at the call
  that gave the parameters). An instantiation that unrolls a loop fewer times
  than another has nothing to prove for the iterations it lacks. An
  instantiation with an integer parameter computed by a function outside the
  standard library (`config[1]` of `comptime config = _gemv_config[...]()`) is
  not verified, with a warning at its launch: the verifier does not evaluate
  the function, and with loop counts and tile sizes unknown next to nothing is
  proven; its launch's clauses, over the same unknown values, are not asked
  either. Launch the kernel with the values written out to verify it for them
  (`gemv_split_k.mojo`). `generic-launched=true` also verifies such a kernel
  for every value of its parameters first, each query within `generic-rlimit`
  (and each loop-invariant candidate within a twentieth of it), and checks only
  what that leaves open per launch. Kernels that are not launched in the module
  are verified for every value of their parameters.
- A write through an origin that names no variable (`MutAnyOrigin`, which
  every kernel tensor has: `c.fill(0)`, `c_ptr[m] += v`) may reach any memory
  a reference or pointer leads to, so what is known about memory is lost
  after it, and at the head of a loop that does it. Not lost: a local
  variable that is only read, assigned, borrowed immutably or passed to a
  range's own methods (a loop's index, a pointer or a size read before the
  loop), and the end and step of such a range. That an immutable borrow is
  not turned into a pointer that is written through is assumed. A call
  whose only arguments that can be written through are references or
  pointers into another address space than the default one (shared or
  global memory: `barrier_ptr[].init(n)`) keeps what is known about local
  variables and arguments in the default space. A call given a mutable
  pointer by value makes nothing unknown: its origin is in its type, not
  among the call's.
- Structs: writing a field (`self.stage = next`) keeps the struct's other
  fields, also at the head of a loop that writes only fields, and where two
  paths join. A field of a struct passed by value is that field of the
  value, so a callee's clause about `self.ptr` is about the caller's
  `x.arr.ptr`. A whole value copied over another (`c = b`, `r.cursor
  = c` of a struct that is copied bit by bit) gives the destination the
  source's fields and drops what was known of its own (`ok_copied`,
  `bad_overwritten`, `bad_field_replaced`). A constructor's `ensures` clause is about `self`, or about
  `result` for one that returns `Self`.
  `rebind[T](x)` is `x`; `Int(i)` of an `Intable` `i` is `i` where it is an
  `Int`, else one value per `i` (assumed a function of it); the pointer of an
  array that is a field has the array's length. A loop's integer parameters
  are bounds its invariants may use (`stage < Self.stage_cnt`). A clause's
  reference argument that has no tracked place (a struct in shared memory)
  is read as unknown; the rest of the clause still counts. A direct call of
  a function in the module forgets only the fields of a mutable argument
  that its body can write (read from the body, not from a contract; not for
  calls through a trait). An argument borrowed immutably keeps its value
  across writes elsewhere, like a never-borrowed local. A field chosen by a
  `comptime if` (`self.m if Self.swap else self.n`) is read as the chosen
  one. A clause on `mut self` is a precondition and a postcondition: a
  method that only reads `self` should take it immutably to state a plain
  precondition.
- `p.unsafe_bitcast[T]()` keeps the bytes: `extent * size_of[old] //
  size_of[T]` elements (of at most 2^40 counted). `size_of[T]()` of a struct
  is one unknown per type. `external_memory[T, address_space=.SHARED,
  ...]()` is the launch's dynamic shared memory: as many `T` as fit in its
  `shared_mem_bytes=`, so a kernel can require
  `external_memory[UInt8, ...]()._extent() >= n`.
- `t.ptr` of a tensor is the same pointer wherever it is read from the same
  tensor value, so a clause can state its extent (`requires t.ptr._extent() >=
  n`); nothing else does.
- Raw pointers: `Pointer._extent()` is how many elements are valid from a
  pointer, for contracts only (it is not computed: `Int.MAX` at run time);
  the pass reads it as an unknown, not negative, per pointer value.
  `p[unsafe_offset=i]` (and the deprecated `p[i]`) require `0 <= i <
  _extent()`; `load[width](i)`, `store[width](i, v)`, `unsafe_load` and
  `unsafe_store` require `0 <= i <= _extent() - width`; `p[]`,
  `load[width]()` and `store(v)` the same at offset 0. It is stated by
  `alloc[T](n)` and `unsafe_alloc` (`n`), `stack_allocation[n, ...]()`
  (`n`), `Pointer(to=x)` (at least 1), `p.unsafe_offset(k)` and `p + k`
  (`k` fewer, for `k >= 0`; a pointer moved backwards has no known
  extent), `List.unsafe_ptr()`, `Span.unsafe_ptr()` and
  `Array.unsafe_ptr()` (at least the length), `DeviceBuffer.unsafe_ptr()`
  (the buffer's length, which `enqueue_create_buffer(n)` states), and by a
  function's own clauses (`requires p._extent() >= n`). Casts of a
  pointer's origin or address space (the implicit mutable-to-immutable
  conversion, `as_imm()`, `unsafe_origin_cast`, ...) keep its extent;
  `unsafe_bitcast` does not. A `DeviceBuffer` passed for a kernel's
  pointer argument has its length as that pointer's extent. A pointer
  whose extent nothing states is reported. Extents are about bounds only;
  whether the memory is still allocated and written is the next point.
- Allocations of the function itself (`allocations.mojo`): memory from
  `unsafe_alloc`, `alloc[T](n)` or `alloc(layout)` must still be allocated at
  every access (`p[]`, `p[unsafe_offset=i]`, `load`, `store`, `unsafe_write`,
  `take_pointee`, ...) and at `free` or `dealloc`, which retire it; an element
  must have been written (`p[i] = v`, `unsafe_write`, `store`) before it is
  read (`p[i]`, `load`, `take_pointee`, or `len(p[])` handed to a function),
  and not moved out since; and where the elements have a destructor to run (a
  struct whose `__deinit__` is written out, or with a field of such a type: a
  `List`, not an `Int`), every element must have been destroyed
  (`unsafe_deinit_pointee`) or moved out (`take_pointee`) before `free` or
  `dealloc`, or the memory leaks them (`bad_list_leak_pointee`,
  `bad_destroyed_all_but_last`). An `Allocation` from `alloc(layout)` is
  followed through `unsafe_ptr()`, `into_managed()` and `into_thin()` (and
  their `unsafe_ptr()`), `unsafe_leak()` and `dealloc(a^)`; `Layout(length=n)`
  states its extent. Memory from `stack_allocation` is never freed: reading it
  before writing it is reported (`bad_stack_uninit`), and so is freeing it
  (`bad_stack_freed`). The pass keeps, per allocation, whether it is
  allocated, the window of elements written in order and not yet destroyed
  (which the invariant search follows through a loop that fills the memory,
  `ok_filled_in_loop`, and one that destroys it front to back,
  `ok_destroyed_in_loop`), whether an element was written outside that window,
  and the elements written on their own (`ok_any_order`; "every element
  destroyed" is then proven element by element, `ok_stray_destroyed`, which
  does not reach through a loop). A pointer moved by `p + k` or
  `p.unsafe_offset(k)`, or cast, points into the same allocation. A pointer
  from `xs.unsafe_ptr()` is retired by a call that may reallocate the list
  (`append`, `insert`, `extend`, `reserve`, `resize`, `shrink`, or its
  destruction; the compiler's lifetime check now rejects the plain case
  itself), not by a write to an element
  (`ok_list_pointer`). These are the pass's own obligations ("that the element
  read is initialized", "that the memory the pointer points into has not been
  freed"), not clauses; a read of a field of an element (`p[].count`) reads
  the element (`bad_field_before_write`): `p[]` cannot carry one (see above), and `__getitem__`
  serves writes too. Only what this function can see: a pointer it did not
  allocate or take from a list (an argument, a field) is taken to be allocated
  and initialized, and a function handed a local pointer by value is taken to
  initialize all of it (`ok_filled_by_callee`, `memcpy`) and, after that, to
  have destroyed what it wished (`ok_handed_then_freed`: the leak check is off
  for that memory); a function that frees through a pointer it is handed is
  not seen. A type the pass cannot look at (a parameter) is taken to have a
  destructor. A pointer chosen by a condition (`p if c else q`) is not
  followed. A span over an allocation (`a.unsafe_span()`, `a.storage()`,
  `s._unchecked_subspan(start=a, end=b)`) is over its memory, and a write
  through it (or through a span over a list's elements, `Span(xs)`) leaves
  the handle's pointer and layout, and a list's fields, known
  (`ok_span_filled`). The compiler itself rejects
  reading an `Allocation` after `dealloc(a^)` and keeps a `ManagedAllocation`
  alive while its pointers are used, so those are not the pass's to report.
- Memory clauses (`memory_clauses.mojo`): `_allocated(p)`,
  `_initialized(p, lo, hi)` and `_uninitialized(p, lo, hi)` (in
  `std.builtin._verification`) state the allocation state above in the
  `requires` and `ensures` of a function that takes a pointer. Inside
  such a function the memory behind the argument is tracked from an
  unknown state (allocated or not, the window of elements written in
  order, whether any was written out of order) that the preconditions
  constrain, and the postconditions are proven at its returns (`fill`,
  `release`, `destroy_lists`; `bad_fill_short`). At a call, the
  preconditions are proven of memory the caller allocated
  (`bad_read_by_contract`, `bad_fill_on_initialized`) and, after the
  call, the memory holds an unknown state the postconditions describe
  (`ok_filled_by_contract`; `bad_use_after_release`, whose callee
  `ensures not _allocated(p)`): the defaults for a pointer handed to a
  function (initialized, leak check off) do not apply to such a callee,
  so `bad_lists_leaked_by_contract` is reported. `_initialized` is about
  the window of elements written in order (an element written out of
  order does not satisfy it); `_uninitialized` says the window lies
  below `lo` or is empty, and that no element was written out of order,
  even for an empty range, so `_uninitialized(p, n, p._extent())` with
  `_initialized(p, 0, n)` pins the state exactly. A callee leaves the
  allocation itself as it was unless an `ensures` names `_allocated`. Of
  a pointer no clause names the predicates hold. A clause may name a
  pointer held in a field of an argument (`self._data` of a span,
  `self._storage.unsafe_ptr()` of a list), and a struct's invariant may
  state its memory (`Strs`; `List` does: the elements below `_len` are
  initialized and the rest of the storage is not, so its `__deinit__`
  is proven to destroy the elements and to free the storage only when
  it was allocated), which every method then proves where it returns
  (`bad_pop_copy`: a copy of the element leaves it initialized). The
  initialized elements are a window written in order, a second window
  above it where an element inside the first was moved out or destroyed
  (`ok_cut_last`), and any others astray (`initv` alone knows them: a
  write below the first window, a third piece). `unsafe_uninit_move_n`
  and `unsafe_uninit_copy_n` of memory the pass tracks move or copy the
  `count` elements as a range (they must be initialized): a shift down
  over a gap joins the windows again, a shift up opens one, which the
  write into it closes (`Strs.ok_remove`, `Strs.ok_insert`,
  `ok_shift_down`; `bad_remove_leaves_gap`, `bad_insert_no_gap`), and
  `unsafe_write_move_from` leaves its source uninitialized. The bits
  of the elements are a version of the memory's values, new at every
  write (which keeps the elements not written) and, for a move or copy
  of a range, those of the source; `_same_elements(dst, src, n)` of
  pointers into memory the function tracks, in a postcondition, says
  the `n` elements at `dst` as it returns are those that were at `src`
  on entry (`ok_shift_down`, `bad_shift_claims_kept`; `List.pop(i)`,
  `_grow_amortized` and `_realloc`, through the Span contracts). A
  pointer's `_extent()` is taken to be below a quarter of the address
  space, so a length below it plus a few does not wrap.
  What a call changes is bounded by the hull of the ranges its
  preconditions name of each pointer (the invariant's included): the
  callee proves where it returns that it wrote or destroyed no element
  outside that hull, and that the elements it leaves initialized are
  contiguous (a destruction inside the window leaves the elements above
  it astray; `bad_cut_claims_tail`, `ok_cut_last`); the caller proves
  the memory it hands over has none astray, and keeps what it knew of
  the elements outside the hull (`ok_head_kept_by_callee`,
  `bad_head_leaked_after_callee`; `destroy_tail` names elements 1 to 3
  only). A callee that names no range of a pointer changes none of its
  elements; one given an immutable reference (`capacity(self)`) changes
  nothing of the memory. A span's constructor and accessors
  (`_unchecked_get`, `__getitem__`, `unsafe_ptr`, `_unchecked_subspan`)
  hand the memory to no one. `_uninitialized` is provable only of a
  range above the windows (destroying a prefix leaves a window above
  it, which is not a state the predicate accepts).
  `Span.unsafe_deinit_elements`,
  `unsafe_init_move_from`, `unsafe_init_copy_from` and `unsafe_init_with`
  carry such clauses (their bodies are not proven: loops over closures
  and bitcast pointers), and `List.shrink` and `List._unchecked_grow`
  gained the preconditions the invariant needs (`new_length >= 0`).
  `List.insert` and `List.pop(i)` are proven through their overlapping
  moves, and `extend(Span)` through `Span`'s invariant (the span's
  length is bounded by its memory, so the new length does not wrap);
  `append` (`_element_is` is only stated) is not.
- A struct with a single integer field and no parameters (an enum-like
  wrapper: `GEMVAlgorithm`, a mode) is represented by that integer: its
  field is the value, `Wrapper(n)` (a constructor that only stores its
  argument, also as a `comptime` constant) is `n`, and its own methods
  whose bodies only read fields, call and return (`__eq__`, `__ne__`,
  `__is__`, `__isnot__`) are evaluated in place. So a clause can say
  `mode is not Mode.FAST or len(xs) > 0`, and a caller that picks the
  mode on a branch establishes it. `Bool.__bool__` is the identity.
- `simd_width_of[dtype]()` is 0 or a power of two up to 256 (assumed from
  the targets' SIMD widths). `dtype in (DType.float32, ...)` of dtype
  literals is one of the comparisons `dtype == ...`.
- A generic layout's `static_shape[k]`, when not -1, is `dim[k]()` of its
  tensors only if the layout is flat: say `comptime assert
  t.LayoutType.flat_rank == t.rank` (the layout's own `flat_rank`;
  `t.flat_rank` is expanded beyond recognition).
- A tile may extend past its tensor's edge (a partial tile, as a kernel
  takes for the last block of a row): `tile[...](*coords)` requires only
  coordinates not negative, and the tile's `_valid_dim[k]()` (contract-only)
  counts the elements memory backs, `clamp(valid - c * size, 0, size)`;
  indexing, `load`, `store` and nested tiles are checked against it, and a
  vectorized view of it holds `valid // size` vectors. A partial tile passed
  to any other function is an obligation that it is whole: that function
  was verified for a tensor every element of which is backed.
- `t.reshape(row_major(Coord(...)))`: the view's dimensions are the
  layout's shape, and it must cover no more elements than `t` validly holds
  (assumed: `t` has no zero stride). Other layouts leave them unknown.
- `TileTensor(storage, row_major(Coord(...)))`, over a pointer or a device
  buffer: the tensor's dimensions are the layout's shape (`m` and 4 for
  `Coord(m, Idx[4])`), which a kernel test builds its arguments with.
  `t.as_imm()` is the same tensor.
- `t.flat_rank` (the layout's shape types flattened and counted) is the
  layout's `flat_rank` witness, as `t.rank` is its `rank`: a `comptime
  assert t.flat_rank == 2` reaches a clause on `t.LayoutType.flat_rank`.
- `x if comptime (c) else y` is the value of the taken arm.
- A local closure (`@__parameter def` in a function) that is only ever
  called is verified where it is called, with its caller's state. One
  handed to a function with a body (`map(len(xs), f)`, `vectorize[4](n,
  g)`, `xs^.deinit_with(d)`, also through a capture of another closure)
  is verified where that body calls it: the body is walked at the call
  (through up to 10 nested bodies: `Dict.deinit_with` reaches its closure
  through five), so the closure sees what the body knows there (`i <
  size`, with `size` the caller's `len(xs)`) and its captures as the
  caller left them, and what it writes to them is what the call writes.
  The library body's own obligations are not this function's, and are
  not reported; the closure's are, and a closure that cannot be walked
  (nested too deeply) is reported as not proven. One passed to a function
  without a body (a launch, an epilogue parameter), or to one whose body
  the walk finds no call of it in (the body hands it on to a launch:
  `elementwise(f, shape, ctx)`), is verified on its own, with nothing
  known of its captures or arguments (`higher_order.mojo`).
  A closure with parameters of its own (`f[4]()`) is walked with that
  call's values; a kernel it launches is verified for them (`launch[4]()`
  launching `kernel[rows]` gives the instantiation `kernel[4]`).
- `min(a, b)` and `max(a, b)` of two integers are the smaller and the
  larger as their dtype compares (signed or unsigned); `align_down(a, b)`
  and `align_up(a, b)` are `a // b` and `ceildiv(a, b)` times `b`.
- A loop that calls a local closure changes what the closure writes.
- The index of a `comptime for` is one unknown per loop, in `[0, end)`
  over `range(end)`, also in a written element (`t[1, j] = v`) and in a
  `Coord`. A loop over a constant range of at most 16 iterations that
  changes an integer variable from outside it (a counter, also in a
  closure it calls) is walked once per iteration instead, so that what
  the iterations do adds up. A `comptime if` arm that is false by
  constants alone is unreachable.
- `range(start, end, step)`: the loop variable is the cursor, a whole
  number of steps from `start`. A loop that only advances its range
  keeps the range's end and step. A counter the body changes beside the
  range is as many steps from its value on entry as the cursor is from
  `start` (a candidate invariant).
- `load[width]` and `store[width]` with a parameter width; of a tile of a
  generic layout they need the parent's rows contiguous: say `comptime
  assert L.rank == 2 and L.flat_rank == 2 and L.static_stride[1] == 1`;
  `size_of[dtype]()` (also called in a clause) is the dtype's size in
  bytes (a power of two up to 32 where the dtype is not a literal);
  `simd_width_of[dtype, target=get_gpu_target()]()` is 16 over that size
  (every GPU target has 128-bit vectors: 0 only for a 256-bit dtype);
  `warp_id()` is `thread_idx.x` over a warp size of 32 or 64.
- `lane_id()` is below `WARP_SIZE`; the warp size of an accelerator the
  stdlib does not hard-code is 32 or 64 (every `GPUInfo` says so); a
  launched kernel's own target is a GPU; `ufloordiv(a, 0)` is 0.
- Queries left open over the warp size and SIMD widths (unknowns with few
  values) are asked once per combination of their values, as constants
  (at most 64 combinations; `case-split=false` turns this off), with
  unsigned quotients exact in those cases.
- `ceildiv(a, b)` (and `a.__ceildiv__(b)`) of integers is `-(a // -b)`
  when signed and the quotient plus one for a nonzero remainder when
  unsigned, as `SIMD` defines it; so a launch with `grid_dim=ceildiv(n,
  16)` establishes `grid_dim <= n // 16` where `n % 16 == 0` is known.
- `divmod(a, b)` of `Int`s and `udivmod(a, b)` are the quotient and
  remainder (floored, or unsigned for `udivmod`); a `comptime for k in
  range(n)` has `0 <= k < n`. In a function generic over tile sizes
  (`tile[BM, BN]`, `row_major[BM, BK]()`), the sizes are the parameters,
  so what is proven holds for every value of them.
- `Int.MAX`, `Int.MIN` and the bounds of the other integer dtypes
  (`max_or_inf`, `min_or_neg_inf`) are their values.
- `x << s`, `x >> s` (arithmetic for a signed dtype) and `~x` of
  integers; a shift by the width or more is an unknown value.
- A helper outside the standard library that has no clauses and one
  `return`, no loop, and is given nothing it could write
  (`def shiftr(a, s): return a >> s if s > 0 else a << -s`, a struct's
  `_k_project`) is evaluated where it is called, when it returns an
  integer or a Boolean and calls nothing but integer and Boolean
  operators (helpers that load through pointers cost solver work on the
  MAX kernels and proved nothing). Its own obligations stay its own.
- A field of a comptime struct value (`Self.swizzle.zzz_mask` in a
  `comptime assert`) is the field a clause reads of that value at run
  time (`self.zzz_mask` when `Self.swizzle(x)` is called). So what the
  compiler checks of a comptime value, a callee's clause can use.
- `xs[v]` with a comptime `v` (`Array.__getitem_param__`) is the element
  where it is read. A `comptime for v in range(n)` without loops of its
  own, whose body changes nothing outside itself but element `v` of some
  arrays (at the loop's own index), and reads none of them, leaves
  each with the element the body stores at every index in the range (a
  quantified fact, for any `n`); what a call in the body returns is one
  value per index. `all([... self.offsets[v] ... for v in range(n)])` in
  a clause is then how one method hands such an array to another. Any
  other store to a comptime-indexed element makes the array unknown.
- A method's clauses do not count as writes of the fields they read
  (`ensures self.base == old(self.base) and all([...])`).
- A mutable origin lent immutably to a call (`muttoimm`: an `imm`
  reference to an element, passed as a pointer offset) is not written.
- An `Optional` comptime parameter built from a value, or left at its
  `None` default, holds one or not where a clause tests it (`fill` of
  `async_copy`).
- `TileTensor(ptr, layout)`: the tensor's `ptr` is that pointer.
- `t._linear_offset(Index(i0, ..., in))`: the element's offset from
  `t.ptr`. As for `t[i0, ..., in]`, a tensor's elements are taken to be
  backed (assumption: its dimensions and strides describe memory its
  pointer has, and its offsets fit its index type). For an index within
  the dimensions the offset is not negative, and where the last stride is
  1 (the layout's own, or `comptime assert L.static_stride[n] == 1` of a
  generic one) the rest of that row follows it: `t.ptr + Int(offset)`
  has `dim[n] - in` elements.
- `comptime assert n == 64 or n == 128 or n == 256` (at most 8 values of
  one integer parameter): the queries are asked once per value, as for
  the SIMD widths. With `n` a constant, quotients and remainders by it
  are linear; a helper generic over a tile size that does not prove for
  every size may prove for each of the sizes it is used with.
- A loop that only reads an array through a mutable reference
  (`self.offsets[v]` in a method of `mut self`) keeps the array's value.
- A variable the body adds a constant to, once, beside `for _ in
  range(n)`, is that constant times the iterations so far (a candidate
  invariant). Not for a parameter amount: write `i * step` then.
- `Bool(scalar)`: what `a and b` yields where `a` is false.
- A `comptime assert` whose condition multiplies or divides unknowns is
  assumed where it only bounds values by constants (`comptime assert
  n // d <= 65536`, or `stage_cnt <= 65536` in a kernel that a launcher
  instantiates with a quotient); any other nonlinear one is not.
- `t.layout.shape[k]()` of a generic layout, as an element of a `Coord`,
  is `t`'s `k`th dimension: `t.reshape(row_major(Coord(Idx[1],
  t.layout.shape[0](), t.layout.shape[1]())))` has dimensions 1 and
  `t`'s. A reshaped view has the tensor's pointer.
- A local variable that debug info names (in a package's functions) is
  not borrowed by that: it keeps its value across writes it cannot be
  reached by, as in the file being compiled.
- A launch's `shared_mem_bytes=` is read from its integer argument, not
  from another optional one (`func_attribute=`); `size_of[S[...]]()` of a
  struct whose parameters a launcher gives is the launcher's.

Not analyzed yet: loops with loop-carried values, and ranges with a step
(`range(a, b, c)`) or over other integer types. Lists built from other iterables
(the generic constructor states no length) have no length contract. The
obligations inside unsupported control flow are reported as not analyzed.
`append` does not state the value it adds (a generic `T` has no `==` to state it
with).

## Run-time checks of preconditions, in the caller

Outside the standard library the parser emits a run-time check for each
`requires` clause that can run (no quantifier). The checks follow the
switch of assertions and nothing else: they are on under `-D ASSERT=all`,
like a `debug_assert`, and gone under `-D ASSERT=none`. A function marked
`@__checked_preconditions` has its preconditions checked like bounds checks
instead (on by default on CPU), also in the standard library:
`List.__getitem__` checks its index this way. A clause can format its
message from values, `requires i < n else ("index ", i, " is out of bounds")`.

A function with such a check is split in two (`splitContractChecks` in
`DeclResolution.cpp`). The function itself keeps its clauses and their
checks, and then only calls `<name>$unchecked`: a copy with the body, where
each precondition is an assumption (`_assume_contract`) instead of a check.
The function is `always_inline("nodebug")`, so each direct caller runs the
checks itself, before elaboration, and a failure reports the call
(`_check_contract_in_caller`), not the clause. Uses that are not direct calls
(a function value, a witness) keep the checks in the function. The forwarding
call is built like the one of a struct's wrapper for an inherited default
method.

Not split, with the check at the function's entry as before: initializers,
functions with a named result, exported functions, implicit conversions,
closures and trait methods.

The verifier sees through the split: a call of the function is a call of
its copy, and the copy is what is verified.

Since the check is code of the caller, the optimizer can fold it against
what the caller knows, and the assumption in the copy lets it drop what the
precondition implies there (with `requires len(a) == len(b)`, the bounds
checks of `b[i]` in a loop over `a`, which then vectorizes).

## Experimental: running proven calls without their checks

`drop-proven-checks` points every direct call in a verified function whose
callee's preconditions are all proven (generically, in every walk of the
call) at the callee's copy without checks: the `$unchecked` copy of a split
function, or, for `List.__getitem__`, a copy the pass makes without the call
of `check_bounds`, which checks what its clause states. That second case is
an assumption about one function, written into the pass.

To build with it, pass `--contract-prover=z3` to `mojo build` (or `kgen`):
the pass then runs inside the compilation pipeline, after the check
pipeline, and reports only the calls whose precondition cannot hold
(`quiet`): what it does not prove keeps its check. The option only sets how
much is proven; whether clauses are checked at all is up to `-D ASSERT`.

```bash
mojo build --contract-prover=z3 main.mojo
```

In a build a proof removes a check only if all it may rest on is checked at
run time or proven (`checked-clauses`, which the build sets from the
module's `ASSERT` define; the reports of `kgen --verify-contracts` keep
taking every clause to hold where the language says it does):

- A function's own preconditions are assumed in its body only where the
  build checks them: every clause that can run under `-D ASSERT=all`, only
  those of functions marked `@__checked_preconditions` by default, none
  under `-D ASSERT=warn`, where a failed check does not stop the program.
  So by default `def at(xs: List[Int], i: Int) requires i < len(xs)` keeps
  the bounds check of its `xs[i]`.
- No check is removed in a function that calls another with a precondition
  that is neither proven at that call nor checked: nothing is known of what
  the callee then does.
- No check is removed in a function whose proofs assume the postconditions
  of a function outside the standard library, unless that function is
  verified in the same run with all its postconditions proven, by proofs
  that hold up in the same way.

- The invariant of a struct outside the standard library is not assumed:
  code outside the struct can write its fields (`c.at = 70000`), which
  nothing checks.

Limits: the last two rules are per function, not per proof, so one such
call costs the function all its removals. The postconditions and invariants
of the standard library are trusted, not checked. A function from another
package that is not verified in the run (`packages=`) is not trusted, even
when the build checks its postconditions.

## Experimental: conditions that are always true or always false

`redundant-conditions` asks of each condition of an `if` or `elif` in the
verified functions (also the ones behind `while`, `and`, `or` and `x if c
else y`) whether what is known where it is reached decides it:

```mojo
def implied(i: Int, j: Int, n: Int) -> Int requires i < j requires j < n:
    if i >= n:  # always false here
        return -1
    return i
```

With `report` it is a warning, "this condition is always false here". With
`drop` the condition is replaced by the constant. Only the choice goes: what
computes the condition stays, and later passes remove it if it has no
effect. `--contract-prover=z3` builds with `drop`, under the rules above for
what a proof may rest on: by default `implied` keeps its test, since nothing
checks its clauses, and under `-D ASSERT=all` it loses it. Nothing is
dropped under `-D ASSERT=none`, where the pass does not run.

Each condition is two queries, with a small limit of their own
(`condition-rlimit`) and none of the retries obligations get: one that is
not decided at once is kept.

Limits:

- A condition that nothing reaches is left as it is, and not reported.
- A condition is decided only if every walk of it agrees, so not one that
  differs between the iterations of an unrolled `comptime for`.
- Nothing is decided in the body of a `for` over a short constant range that
  the verifier walks once per iteration (`unrollRangeLoop`): that walk leaves
  out the test that ends the loop.
- Nothing is dropped in a function with code the verifier does not follow,
  nor in closures and kernels verified only where they are called or launched.
- A call is taken to write the local variables that the types of its
  arguments name, whichever way it reaches them (a struct with a `Pointer` to
  a list, whose destructor appends to it), and for an `AnyOrigin` those whose
  address was taken. A write through a pointer cast to an untracked origin
  (`unsafe_origin_cast[MutUnsafeUntrackedOrigin]`) is not seen. The iterators
  of the standard library's collections and the assertions of `std.testing`
  are taken to write nothing they are given, unless a type outside the
  standard library has its own copy, move or destructor there.
- A test kept as a second line of defence against a wrong contract is
  redundant by the contract, and is dropped with the others.

## The same answers on every machine

Every query has a work limit (z3's `rlimit`), none a time limit, so what
is proven does not depend on how fast or how busy the machine is. Queries
over the integers have limits of their own (`int-rlimit`, `range-rlimit`):
a unit of nonlinear integer work can take a thousand times longer than a
bit-vector one, and z3's own `:timeout` does not stop such a query on
time. The one clock left is `wall-seconds`, which stops a solver process
that hangs; a run it stops is reported in the summary (`N solver runs
were stopped ...`), and its result is then not to be trusted. The cap
counts the time the process could run, not the time that passed: a
machine that sleeps stops the solver too.

The scripts of a function run in one z3 process, kept alive from the
first to the last. A script is the function's facts (its declarations,
definitions and assertions, which only grow as the pass walks the
function) followed by its queries, each in a `(push) ... (pop)`; the
process reads the facts it has not seen yet and then the queries. What
the solver learns of the facts stays with it: finding a model of them
and the path condition is most of what a query answered by a model
costs, and a fresh process finds it again at every query. A function
with many loops asks fifty such queries in a row (the loop-invariant
rounds), and the chain ran in a third of the time this way. A script
that drops a fact already sent, or resets the solver (case splits, the
integer retry), gets a fresh process. Each script keeps its own
`wall-seconds` cap; a process stopped at it is started again for the
next script.

## Expected results

| File                 | Must stay unproven | Should be proven |
|----------------------|--------------------|------------------|
| `straight_line.mojo` | all `bad_*`        | all `ok_*`       |
| `loops.mojo`         | all `bad_*`        | all `ok_*`       |
| `postconditions.mojo`| all `bad_*`        | all `ok_*`       |
| `comptime.mojo`      | all `bad_*`        | all `ok_*`       |
| `lists.mojo`         | all `bad_*`        | all `ok_*`       |
| `spans.mojo`         | all `bad_*`        | all `ok_*`       |
| `arrays.mojo`        | all `bad_*`        | all `ok_*`       |
| `collections.mojo`   | all `bad_*`        | all `ok_*`       |
| `strings.mojo`       | all `bad_*`        | all `ok_*`       |
| `assertions.mojo`    | all `bad_*`        | all `ok_*`       |
| `traits.mojo`        | all `bad_*`, `Bad*`| all `ok_*`       |
| `tensors.mojo`       | all `bad_*`        | all `ok_*`       |
| `kernels.mojo`       | all `bad_*`        | all `ok_*`       |
| `pointers.mojo`      | all `bad_*`        | all `ok_*`       |
| `structs.mojo`       | all `bad_*`        | all `ok_*`       |
| `higher_order.mojo`  | all `bad_*`        | all `ok_*`       |
| `optionals.mojo`     | all `bad_*`        | all `ok_*`       |
| `matches.mojo`       | all `bad_*`        | all `ok_*`       |
| `allocations.mojo`   | all `bad_*`        | all `ok_*`       |
| `memory_clauses.mojo` | all `bad_*`       | all `ok_*`       |
| `type_invariants.mojo` | all `bad_*`      | all `ok_*` (with `type-invariants=true`) |
| `invariant_updates.mojo` | all `bad_*`    | all `ok_*` (with `type-invariants=true`) |
| `pointer_memory.mojo` | all `bad_*`       | all `ok_*`       |
| `gemv_split_k.mojo`  | (none)             | all `ok_*`       |
| `gemm_mma_cpasync.mojo` | (none)          | all `ok_*`       |
| `matmul_dispatch.mojo` | (none)           | (a corpus driver, nothing expected) |

`redundant_conditions.mojo`, with `redundant-conditions=report`: a warning at
each line marked `REDUNDANT`, and no other.
