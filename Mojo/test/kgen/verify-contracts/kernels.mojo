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
# GPU kernels that state their launch configuration as `requires` clauses, and
# the launches that must establish it, for `verify-contracts`; see README.md.
# Needs the `max` and `layout` packages on the import path (see README.md).

from layout import (
    Coord,
    Idx,
    TensorLayout,
    TileTensor,
    row_major,
    stack_allocation,
)
from max.gpu import (
    WARP_SIZE,
    block_dim,
    block_idx,
    global_idx,
    grid_dim,
    lane_id,
    thread_idx,
    warp_id,
)
from max.gpu.host import DeviceContext, default_accelerator
from max.gpu.memory import external_memory
import max.gpu.primitives.warp as warp
from std.math import ceildiv
from std.math.uutils import udivmod, ufloordiv
from std.sys.info import (
    is_gpu,
    is_nvidia_gpu,
    simd_width_of,
    size_of,
)

comptime LD = type_of(row_major(1, 1))  # dimensions known at run time
comptime L88 = type_of(row_major[8, 8]())


# --- must be PROVEN ---
def ok_tiled_kernel(c: TileTensor[DType.float32, LD, MutAnyOrigin])
    requires (
        grid_dim.y <= Int(c.dim[0]()) // 16
        and grid_dim.x <= Int(c.dim[1]()) // 16
        and block_dim.x == 256
    ):
    # One 16 x 16 tile per block, one element per thread.
    var dst = c.tile[16, 16](block_idx.y, block_idx.x)
    var row, col = udivmod(thread_idx.x, 16)
    dst[row, col] = 0


def ok_generic_kernel[
    L: TensorLayout, BM: Int, BN: Int
](c: TileTensor[DType.float32, L, MutAnyOrigin])
    requires (
        grid_dim.y <= Int(c.dim[0]()) // BM
        and grid_dim.x <= Int(c.dim[1]()) // BN
        and block_dim.x == BM * BN
    ):
    # The tile sizes are parameters: proven for every `BM` and `BN`.
    var dst = c.tile[BM, BN](block_idx.y, block_idx.x)
    var row, col = udivmod(thread_idx.x, BN)
    dst[row, col] = 0


def ok_shared_tile[BK: Int](i: Int) -> Float32:
    var s = stack_allocation[dtype=DType.float32](row_major[4, BK]())
    var sum: Float32 = 0
    if 0 <= i and i < 4:
        comptime for k in range(BK):
            sum += s[i, k]  # `k` is in `[0, BK)`
    return sum


def ok_launch(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())
    var n = Int(c.dim[1]())
    ctx.enqueue_function[ok_tiled_kernel](
        c, grid_dim=(n // 16, m // 16), block_dim=256
    )


def ok_comptime_for(t: TileTensor[DType.float32, L88, MutAnyOrigin]) -> Float32:
    var sum: Float32 = 0
    comptime for k in range(8):
        sum += t[7, k]
    return sum


def ok_sized_kernel[N: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    # Not for every `N`, but for the one launched: proven for that size.
    t[7, N - 1] = 0


def ok_launch_sized(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    ctx.enqueue_function[ok_sized_kernel[8]](t, grid_dim=1, block_dim=1)


def ok_partial_kernel[
    dtype: DType, N: Int
](t: TileTensor[dtype, L88, MutAnyOrigin]):
    t[7, N - 1] = 0


def ok_launch_partial[
    dtype: DType
](ctx: DeviceContext, t: TileTensor[dtype, L88, MutAnyOrigin]) raises:
    # The launcher's `dtype` stays unknown; the size is fixed.
    ctx.enqueue_function[ok_partial_kernel[dtype, 8]](
        t, grid_dim=1, block_dim=1
    )


def ok_through_kernel[N: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    t[7, N - 1] = 0


def ok_launch_through[
    N: Int
](ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]) raises:
    ctx.enqueue_function[ok_through_kernel[N]](t, grid_dim=1, block_dim=1)


def ok_specialize(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    # `N` is fixed here, one call out from the launch.
    ok_launch_through[8](ctx, t)


def ok_launch_compiled(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    # Compiled first, then launched: the same check.
    var m = Int(c.dim[0]())
    var n = Int(c.dim[1]())
    var f = ctx.compile_function[ok_tiled_kernel]()
    ctx.enqueue_function(f, c, grid_dim=(n // 16, m // 16), block_dim=256)


def ok_compiled_kernel[N: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    t[7, N - 1] = 0


def ok_launch_compiled_sized(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    var f = ctx.compile_function[ok_compiled_kernel[8]]()
    ctx.enqueue_function(f, t, grid_dim=1, block_dim=1)


def ok_launch_ceildiv(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())
    var n = Int(c.dim[1]())
    if m % 16 == 0 and n % 16 == 0:
        # The grid rounded up is the exact one when 16 divides the sizes.
        ctx.enqueue_function[ok_tiled_kernel](
            c, grid_dim=(ceildiv(n, 16), ceildiv(m, 16)), block_dim=256
        )


def ok_host_kernel[
    F: ImplicitlyCopyable & def(Int) -> Float32
](c: TileTensor[DType.float32, LD, MutAnyOrigin], f: F)
    requires grid_dim.x <= Int(c.dim[0]()) and Int(c.dim[1]()) > 0:
    c[block_idx.x, 0] = f(block_idx.x)


def ok_launch_host_arg(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())

    def value(i: Int) {var m} -> Float32:
        return Float32(i + m)

    if Int(c.dim[1]()) > 0:
        # A closure passed by host layout, the kernel's last argument.
        ctx.enqueue_function[ok_host_kernel[type_of(value)]](
            c, host_args=(value,), grid_dim=m, block_dim=1
        )


def ok_pointer_kernel(
    dst: Pointer[Float32, MutAnyOrigin],
    src: Pointer[Float32, MutAnyOrigin],
    n: Int,
)
    requires n >= 0 and dst._extent() >= n and src._extent() >= n:
    # Raw pointers with their extent stated as a precondition.
    var i = global_idx.x
    if i < n:
        dst[unsafe_offset=i] = src[unsafe_offset=i] + 1


def ok_launch_buffers(ctx: DeviceContext, n: Int) raises:
    var dst = ctx.enqueue_create_buffer[DType.float32](n)
    var src = ctx.enqueue_create_buffer[DType.float32](n)
    if n >= 0:
        # A buffer passed for a pointer: its length is the extent.
        ctx.enqueue_function[ok_pointer_kernel](
            dst, src, n, grid_dim=n // 32 + 1, block_dim=32
        )


def ok_launch_unsafe_ptrs(ctx: DeviceContext, n: Int) raises:
    var dst = ctx.enqueue_create_buffer[DType.float32](n)
    var src = ctx.enqueue_create_buffer[DType.float32](n)
    if n >= 0:
        ctx.enqueue_function[ok_pointer_kernel](
            dst.unsafe_ptr(),
            src.unsafe_ptr(),
            n,
            grid_dim=n // 32 + 1,
            block_dim=32,
        )


def ok_warp_size_on_gpu(p: Pointer[Float32, MutAnyOrigin], n: Int) -> Float32
    requires p._extent() >= n:
    comptime assert is_gpu(), "a GPU function"
    if n >= 64:
        return p[unsafe_offset=WARP_SIZE - 1]  # 32 or 64 on a GPU
    return 0


def nvidia_kernel(dst: Pointer[Int, MutAnyOrigin], n: Int)
    requires dst._extent() >= n:
    comptime assert is_nvidia_gpu(), "uses NVIDIA's warp of 32"
    comptime assert WARP_SIZE == 32
    if thread_idx.x < n:
        dst[unsafe_offset=thread_idx.x] = WARP_SIZE


def ok_launch_on_nvidia(ctx: DeviceContext) raises:
    var buf = ctx.enqueue_create_buffer[DType.int](64)
    comptime if default_accelerator().is_nvidia_gpu():
        ctx.enqueue_function[nvidia_kernel](
            buf, len(buf), grid_dim=1, block_dim=64
        )  # the build's accelerator is NVIDIA's


def warp_rows(out_rows: Pointer[Float32, MutAnyOrigin], m: Int)
    requires out_rows._extent() >= m:
    var row = warp.broadcast(ufloordiv(global_idx.x, WARP_SIZE))
    if row < m:
        out_rows[unsafe_offset=row] = 0  # lane 0's row: also >= 0


def holds(claim: Bool) requires claim:
    pass


def ok_broadcast_bounds():
    var t = warp.shuffle_idx(thread_idx.x, 0)
    holds(t < block_dim.x)  # every thread's is below


def ok_static_extent(a: TileTensor[mut=False, ...]):
    comptime assert a.rank == 2
    comptime assert a.LayoutType.flat_rank == 2  # no nested mode
    comptime if a.static_shape[1] > -1:
        holds(Int(a.dim[1]()) == a.static_shape[1])


def is_router[dtype: DType, static_K: Int](out result: Bool)
    ensures result == (dtype == .float32 and static_K == 6144):
    result = dtype == .float32 and static_K == 6144


def ok_static_router(a: TileTensor[mut=False, ...]):
    # gemv's MiniMax branch: a K of 6144 known at compile time is a multiple
    # of every SIMD width.
    comptime assert a.rank == 2
    comptime assert a.LayoutType.flat_rank == 2
    comptime has_K = a.static_shape[1] > -1
    comptime static_K = a.static_shape[1] if has_K else -1
    comptime simd_width = simd_width_of[a.dtype]()
    if has_K and is_router[a.dtype, static_K]():
        holds(Int(a.dim[1]()) % simd_width == 0)


def ok_lane_in_warp():
    comptime assert is_gpu(), "a GPU function"
    holds(lane_id() < WARP_SIZE)  # below the warp size, not only below 64


def ok_warp_simd_product[dt: DType]():
    # A product of two unknowns with few values: decided per case.
    comptime width = simd_width_of[dt]()
    holds((WARP_SIZE * width) % width == 0)


def ok_partial_tile(
    t: TileTensor[DType.float32, LD, MutAnyOrigin], j: Int
) -> Float32:
    # The last tile of a row may extend past it: its accesses are checked
    # against what memory backs.
    if Int(t.dim[0]()) > 0 and 0 <= j and j < 1000:
        var tile = t.tile[1, 32](0, j)
        if j * 32 + 5 < Int(t.dim[1]()):
            return tile[0, 5]
    return 0


def ok_reshape(t: TileTensor[DType.float32, LD, MutAnyOrigin], n: Int):
    if n > 0 and Int(t.dim[0]()) == 1 and Int(t.dim[1]()) == n:
        var flat = t.reshape(row_major(Coord(n, 1)))
        flat[n - 1, 0] = 0  # the view is n x 1


def ok_local_closure(t: TileTensor[DType.float32, LD, MutAnyOrigin], i: Int):
    def write() raises {imm}:
        t[0, i] = 0  # checked at the call, where `i` is in bounds

    if Int(t.dim[0]()) > 0 and 0 <= i and i < Int(t.dim[1]()):
        try:
            write()
        except:
            pass


def ok_rows_kernel[rows: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    # For the `rows` the closure's call gives its launch.
    t[2 * rows - 1, 0] = 0


def ok_launch_in_closure(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    def launch[rows: Int]() raises {imm}:
        ctx.enqueue_function[ok_rows_kernel[rows]](t, grid_dim=1, block_dim=1)

    launch[4]()


def ok_per_warp_kernel[
    threads: Int
](c: TileTensor[DType.float32, LD, MutAnyOrigin])
    requires block_dim.x == threads:
    # One slot per warp of the block: `warp_id()` is `thread_idx.x` over the
    # warp size (of the GPU it is launched on).
    var s = stack_allocation[dtype=DType.float32](
        row_major[1, threads // WARP_SIZE]()
    )
    s[0, warp_id()] = 0


def ok_launch_per_warp(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    ctx.enqueue_function[ok_per_warp_kernel[128]](c, grid_dim=1, block_dim=128)


def ok_unrolled_kernel[n: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    # Unrolled `n` times, as elaboration does: the launch with fewer
    # iterations has nothing to prove for the later ones.
    var row = 0
    comptime for _ in range(n):
        t[row, 0] = 0
        row += 2


def ok_launch_unrolled(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    ctx.enqueue_function[ok_unrolled_kernel[2]](t, grid_dim=1, block_dim=1)
    ctx.enqueue_function[ok_unrolled_kernel[4]](t, grid_dim=1, block_dim=1)


def ok_size_of_call(xs: List[Int], k: Int) -> Int
    requires 0 <= k < 16 // size_of[DType.float32]():
    # A clause calls `size_of`; the body's `comptime` is the same 4 bytes.
    comptime w = 16 // size_of[DType.float32]()
    if len(xs) == w:
        return xs[k]
    return 0


def ok_tile_load[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int) -> Float32:
    # A tile keeps its parent's strides: of a flat parent whose rows are
    # contiguous, four consecutive elements of a row may be loaded.
    comptime assert (
        L.rank == 2 and L.flat_rank == 2 and L.static_stride[1] == 1
    ), "rows must be contiguous"
    if 0 <= i and i < Int(t.dim[0]()) // 2 and Int(t.dim[1]()) >= 8:
        var tile = t.tile[2, 8](i, 0)
        return tile.load[4](Coord(1, 4))[0]
    return 0


def ok_shared_kernel(t: TileTensor[DType.float32, L88, MutAnyOrigin])
    requires (
        external_memory[
            UInt8,
            address_space=.shared,
            alignment=16,
        ]()._extent()
        >= 64
    ):
    # The launch's dynamic shared memory: what `shared_mem_bytes=` gives.
    var smem = external_memory[UInt8, address_space=.shared, alignment=16]()
    smem[unsafe_offset=63] = 0


def ok_launch_shared(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    ctx.enqueue_function[ok_shared_kernel](
        t, grid_dim=1, block_dim=1, shared_mem_bytes=64
    )


def ok_gpu_simd_width(xs: List[Int]) -> Int:
    comptime w = simd_width_of[DType.float32, target=default_accelerator()]()
    if len(xs) == 5:
        return xs[w]  # 4: every GPU target has 128-bit vectors
    return 0


def ok_gpu_simd_width_any[dt: DType](xs: List[Int]) -> Int:
    comptime w = simd_width_of[dt, target=default_accelerator()]()
    if len(xs) == 17:
        return xs[w]  # at most 16, for a one-byte dtype
    return 0


def ok_linear_offset[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int, j: Int) -> Float32
    requires 0 <= i < Int(t.dim[0]()) and 0 <= j <= Int(t.dim[1]()) - 4:
    # The element's offset from `t.unsafe_ptr()`: with contiguous rows, the rest of
    # the row follows it.
    comptime assert (
        L.rank == 2 and L.flat_rank == 2 and L.static_stride[1] == 1
    ), "rows must be contiguous"
    var offset = t.layout[linear_idx_type=type_of(t).linear_idx_type](
        Coord(i, j)
    )
    return t.unsafe_ptr().unsafe_offset(Int(offset))[unsafe_offset=3]


def _same(a: Int, b: Int) -> Int requires a == b:
    return a


def ok_batched_view[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin]) -> Int:
    # A view with a batch of 1 in front: the layout's own extents, of its
    # coordinate types, are the tensor's dimensions.
    comptime assert L.rank == 2, "rows and columns"
    var view = t.reshape(
        row_major(Coord(Idx[1], t.layout.shape[0](), t.layout.shape[1]()))
    )
    return _same(Int(view.dim[1]()), Int(t.dim[0]())) + _same(
        Int(view.dim[0]()), 1
    )


# --- must stay UNPROVEN ---
def bad_unguarded_kernel(c: TileTensor[DType.float32, LD, MutAnyOrigin]):
    # Nothing relates the grid to the tensor.
    var dst = c.tile[16, 16](block_idx.y, block_idx.x)
    dst[0, 0] = 0


def bad_launch_rounded_up(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())
    var n = Int(c.dim[1]())
    # The last tile of a dimension that is not a multiple of 16 is partial.
    ctx.enqueue_function[ok_tiled_kernel](
        c, grid_dim=(ceildiv(n, 16), ceildiv(m, 16)), block_dim=256
    )


def bad_launch_block(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())
    var n = Int(c.dim[1]())
    ctx.enqueue_function[ok_tiled_kernel](
        c, grid_dim=(n // 16, m // 16), block_dim=128
    )


def bad_launch_swapped(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())
    var n = Int(c.dim[1]())
    ctx.enqueue_function[ok_tiled_kernel](
        c, grid_dim=(m // 16, n // 16), block_dim=256
    )


def bad_comptime_for(
    t: TileTensor[DType.float32, L88, MutAnyOrigin]
) -> Float32:
    var sum: Float32 = 0
    comptime for k in range(9):
        sum += t[7, k]
    return sum


def bad_sized_kernel[N: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    t[7, N - 1] = 0  # launched with 9 below, past the row


def bad_launch_sized(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    ctx.enqueue_function[bad_sized_kernel[8]](t, grid_dim=1, block_dim=1)
    ctx.enqueue_function[bad_sized_kernel[9]](t, grid_dim=1, block_dim=1)


def bad_partial_kernel[
    dtype: DType, N: Int
](t: TileTensor[dtype, L88, MutAnyOrigin]):
    t[7, N - 1] = 0  # the launcher below passes any `N`


def bad_launch_unsized[
    N: Int
](ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]) raises:
    ctx.enqueue_function[bad_partial_kernel[DType.float32, N]](
        t, grid_dim=1, block_dim=1
    )


def bad_through_kernel[N: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    t[7, N - 1] = 0  # specialized with 9 two calls out


def bad_launch_through[
    N: Int
](ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]) raises:
    ctx.enqueue_function[bad_through_kernel[N]](t, grid_dim=1, block_dim=1)


def bad_specialize(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    bad_launch_through[8](ctx, t)
    bad_launch_through[9](ctx, t)


def bad_launch_compiled(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())
    var n = Int(c.dim[1]())
    var f = ctx.compile_function[ok_tiled_kernel]()
    ctx.enqueue_function(f, c, grid_dim=(n // 16 + 1, m // 16), block_dim=256)


def bad_compiled_kernel[
    N: Int
](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    t[7, N - 1] = 0  # compiled with 9 below


def bad_launch_compiled_sized(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    var f = ctx.compile_function[bad_compiled_kernel[9]]()
    ctx.enqueue_function(f, t, grid_dim=1, block_dim=1)


def bad_launch_host_arg(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    var m = Int(c.dim[0]())

    def value(i: Int) {var m} -> Float32:
        return Float32(i + m)

    if Int(c.dim[1]()) > 0:
        ctx.enqueue_function[ok_host_kernel[type_of(value)]](
            c,
            host_args=(value,),
            grid_dim=m + 1,
            block_dim=1,  # one block too many
        )


def bad_pointer_kernel(dst: Pointer[Float32, MutAnyOrigin], n: Int):
    var i = global_idx.x
    if i < n:
        dst[unsafe_offset=i] = 0  # nothing states the extent of `dst`


def bad_launch_short_buffer(ctx: DeviceContext, n: Int) raises:
    var dst = ctx.enqueue_create_buffer[DType.float32](n)
    var src = ctx.enqueue_create_buffer[DType.float32](n - 1)
    if n >= 0:
        ctx.enqueue_function[ok_pointer_kernel](
            dst, src, n, grid_dim=n // 32 + 1, block_dim=32
        )


def bad_warp_size_anywhere(p: Pointer[Float32, MutAnyOrigin], n: Int) -> Float32
    requires p._extent() >= n:
    if n >= 64:
        return p[unsafe_offset=WARP_SIZE - 1]  # 0 on a host: offset -1
    return 0


def bad_launch_on_amd(ctx: DeviceContext) raises:
    var buf = ctx.enqueue_create_buffer[DType.int](64)
    comptime if default_accelerator().is_amd_gpu():
        ctx.enqueue_function[nvidia_kernel](
            buf, len(buf), grid_dim=1, block_dim=64
        )  # an AMD GPU: neither assertion holds


def bad_launch_anywhere(ctx: DeviceContext) raises:
    var buf = ctx.enqueue_create_buffer[DType.int](64)
    ctx.enqueue_function[nvidia_kernel](
        buf, len(buf), grid_dim=1, block_dim=64
    )  # nothing says which accelerator


def bad_broadcast_own_value():
    var t = warp.broadcast(thread_idx.x)
    holds(t == thread_idx.x)  # lane 0's, not this thread's


def bad_broadcast_load(p: Pointer[Int, MutAnyOrigin], n: Int)
    requires p._extent() >= n:
    if n > 0:
        var v = warp.broadcast(p[unsafe_offset=0])
        holds(v == p[unsafe_offset=0])  # memory is not copied


def bad_static_extent_nested(a: TileTensor[mut=False, ...]):
    comptime assert a.rank == 2
    comptime if a.static_shape[1] > -1:
        # A nested mode 0 makes `static_shape[1]` a leaf of it.
        holds(Int(a.dim[1]()) == a.static_shape[1])


def bad_static_extent_unknown(a: TileTensor[mut=False, ...]):
    comptime assert a.rank == 2
    comptime assert a.LayoutType.flat_rank == 2
    holds(Int(a.dim[1]()) == a.static_shape[1])  # -1 when known at run time


def bad_partial_tile(
    t: TileTensor[DType.float32, LD, MutAnyOrigin], j: Int
) -> Float32:
    if Int(t.dim[0]()) > 0 and j >= 0:
        var tile = t.tile[1, 32](0, j)
        return tile[0, 5]  # past the edge for the last tile
    return 0


def bad_reshape_larger(t: TileTensor[DType.float32, LD, MutAnyOrigin], n: Int):
    if n > 0 and Int(t.dim[0]()) == 1 and Int(t.dim[1]()) == n:
        var big = t.reshape(row_major(Coord(n + 1, 1)))  # one too many
        big[0, 0] = 0


def bad_local_closure(t: TileTensor[DType.float32, LD, MutAnyOrigin], i: Int):
    def write() raises {imm}:
        t[0, i] = 0

    try:
        write()  # nothing bounds `i` here
    except:
        pass


def bad_rows_kernel[rows: Int](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    t[2 * rows - 1, 0] = 0


def bad_launch_in_closure(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    def launch[rows: Int]() raises {imm}:
        ctx.enqueue_function[bad_rows_kernel[rows]](t, grid_dim=1, block_dim=1)

    launch[4]()
    launch[5]()  # row 9 of 8


def bad_per_warp_kernel[
    threads: Int
](c: TileTensor[DType.float32, LD, MutAnyOrigin])
    requires block_dim.x == threads:
    var s = stack_allocation[dtype=DType.float32](
        row_major[1, threads // WARP_SIZE - 1]()
    )
    s[0, warp_id()] = 0  # one slot short


def launch_short_per_warp(
    ctx: DeviceContext, c: TileTensor[DType.float32, LD, MutAnyOrigin]
) raises:
    ctx.enqueue_function[bad_per_warp_kernel[128]](c, grid_dim=1, block_dim=128)


def bad_unrolled_kernel[
    n: Int
](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    var row = 0
    comptime for _ in range(n):
        t[row, 0] = 0  # the fifth iteration writes row 8 of 8
        row += 2


def launch_unrolled_past(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    ctx.enqueue_function[bad_unrolled_kernel[2]](t, grid_dim=1, block_dim=1)
    ctx.enqueue_function[bad_unrolled_kernel[5]](t, grid_dim=1, block_dim=1)


def bad_size_of_call(xs: List[Int], k: Int) -> Int
    requires 0 <= k <= 16 // size_of[DType.float32]():
    comptime w = 16 // size_of[DType.float32]()
    if len(xs) == w:
        return xs[k]  # k may be 4
    return 0


def _pick_rows() -> Int:
    return 4


def opaque_rows_kernel[
    rows: Int
](t: TileTensor[DType.float32, L88, MutAnyOrigin]):
    t[2 * rows - 1, 0] = 0


def bad_launch_opaque(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    # `rows` is computed by a function the verifier does not evaluate: the
    # kernel is not verified for this launch, which is reported here.
    comptime rows = _pick_rows()
    ctx.enqueue_function[opaque_rows_kernel[rows]](t, grid_dim=1, block_dim=1)


def bad_tile_load[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int) -> Float32:
    comptime assert L.rank == 2 and L.flat_rank == 2, "flat"
    if 0 <= i and i < Int(t.dim[0]()) // 2 and Int(t.dim[1]()) >= 8:
        var tile = t.tile[2, 8](i, 0)
        return tile.load[4](Coord(1, 4))[0]  # the row stride may not be 1
    return 0


def bad_tile_load_past[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int) -> Float32:
    comptime assert (
        L.rank == 2 and L.flat_rank == 2 and L.static_stride[1] == 1
    ), "rows must be contiguous"
    if 0 <= i and i < Int(t.dim[0]()) // 2 and Int(t.dim[1]()) >= 8:
        var tile = t.tile[2, 8](i, 0)
        return tile.load[4](Coord(1, 5))[0]  # 5 + 4 > 8
    return 0


def bad_shared_kernel(t: TileTensor[DType.float32, L88, MutAnyOrigin])
    requires (
        external_memory[
            UInt8,
            address_space=.shared,
            alignment=16,
        ]()._extent()
        >= 64
    ):
    var smem = external_memory[UInt8, address_space=.shared, alignment=16]()
    smem[unsafe_offset=64] = 0  # one past what the clause asks for


def launch_shared(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    ctx.enqueue_function[bad_shared_kernel](
        t, grid_dim=1, block_dim=1, shared_mem_bytes=64
    )


def bad_launch_shared_short(
    ctx: DeviceContext, t: TileTensor[DType.float32, L88, MutAnyOrigin]
) raises:
    ctx.enqueue_function[ok_shared_kernel](
        t, grid_dim=1, block_dim=1, shared_mem_bytes=32
    )  # the kernel needs 64 bytes


def bad_gpu_simd_width_any[dt: DType](xs: List[Int]) -> Int:
    comptime w = simd_width_of[dt, target=default_accelerator()]()
    if len(xs) == 17:
        return xs[w - 1]  # the width is 0 for a 256-bit dtype
    return 0


def bad_linear_offset[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int, j: Int) -> Float32
    requires 0 <= i < Int(t.dim[0]()) and 0 <= j <= Int(t.dim[1]()) - 4:
    comptime assert (
        L.rank == 2 and L.flat_rank == 2 and L.static_stride[1] == 1
    ), "rows must be contiguous"
    var offset = t.layout[linear_idx_type=type_of(t).linear_idx_type](
        Coord(i, j)
    )
    return t.unsafe_ptr().unsafe_offset(Int(offset))[
        unsafe_offset=4
    ]  # past the row


def bad_linear_offset_strided[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin], i: Int, j: Int) -> Float32
    requires 0 <= i < Int(t.dim[0]()) and 0 <= j <= Int(t.dim[1]()) - 4:
    comptime assert L.rank == 2 and L.flat_rank == 2  # any last stride
    var offset = t.layout[linear_idx_type=type_of(t).linear_idx_type](
        Coord(i, j)
    )
    return t.unsafe_ptr().unsafe_offset(Int(offset))[unsafe_offset=3]


def bad_batched_view[
    L: TensorLayout
](t: TileTensor[DType.float32, L, MutAnyOrigin]) -> Int:
    comptime assert L.rank == 2, "rows and columns"
    var view = t.reshape(
        row_major(Coord(Idx[1], t.layout.shape[0](), t.layout.shape[1]()))
    )
    return _same(Int(view.dim[1]()), Int(t.dim[1]()))  # rows, not columns
