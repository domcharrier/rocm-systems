# MIT License
#
# Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

__author__ = "Advanced Micro Devices, Inc."

"""Cooperative groups.

A group is a set of threads that can be synchronized together. The two
HIP gives a kernel for free are the block, which `syncthreads` has
always covered, and the grid, which needs a cooperative launch.

Unlike CUDA, where a group is a handle obtained from the runtime, HIP's
barriers take no arguments. The group value is therefore empty and only
its type carries information, which is what decides where `sync` lands.
"""

from llvmlite import ir
from numba.core import cgutils, types
from numba.core.extending import overload, overload_method
from numba.core.typing import signature

from numba import hip
from numba.hip.extending import intrinsic
from numba.hip.typing_lowering.types import (
    GridGroup as GridGroupType,
    ThreadBlockGroup as ThreadBlockGroupType,
    grid_group,
    thread_block_group,
)

# The wrapper `hipextensions` compiles into the device library. The
# dispatcher looks for this name to decide whether a launch has to be
# cooperative, so the two have to agree.
GRID_SYNC_SYMBOL = "NUMBA_HIP_GRID_SYNC"


class GridGroup:
    """Every thread of a cooperative kernel launch."""

    def sync(self) -> None:
        """Wait for every thread in the grid.

        Requires a cooperative launch, which Numba HIP selects on its
        own once a kernel calls this.
        """

    def size(self) -> int:
        """How many threads the grid has."""

    def thread_rank(self) -> int:
        """Where this thread sits in the grid, counted from zero."""


class ThreadBlockGroup:
    """Every thread of the current block."""

    def sync(self) -> None:
        """Wait for every thread in the block."""

    def size(self) -> int:
        """How many threads the block has."""

    def thread_rank(self) -> int:
        """Where this thread sits in the block, counted from zero."""


def this_grid() -> GridGroup:
    """Get the grid group."""
    return GridGroup()


def this_thread_block() -> ThreadBlockGroup:
    """Get the block group."""
    return ThreadBlockGroup()


def _empty_group(group_type):
    """A group that carries nothing.

    CUDA passes a handle from `cudaCGGetIntrinsicHandle` to every group
    operation. HIP has no such handle, so the value is a placeholder and
    the type is what the lowering dispatches on.
    """

    @intrinsic
    def impl(typingctx):
        def codegen(context, builder, sig, args):
            return context.get_constant(types.int64, 0)

        return signature(group_type), codegen

    return impl


_this_grid = _empty_group(grid_group)
_this_thread_block = _empty_group(thread_block_group)


@intrinsic
def _grid_group_sync(typingctx, group):
    sig = signature(types.void, group)

    def codegen(context, builder, sig, args):
        fnty = ir.FunctionType(ir.VoidType(), ())
        fn = cgutils.get_or_insert_function(
            builder.module, fnty, GRID_SYNC_SYMBOL
        )
        fn.attributes.add("convergent")
        builder.call(fn, ())

    return sig, codegen


@overload(this_grid, target="hip")
def _ol_this_grid():
    def impl():
        return _this_grid()

    return impl


@overload(this_thread_block, target="hip")
def _ol_this_thread_block():
    def impl():
        return _this_thread_block()

    return impl


@overload_method(GridGroupType, "sync", target="hip")
def _ol_grid_group_sync(group):
    def impl(group):
        _grid_group_sync(group)

    return impl


@overload_method(GridGroupType, "size", target="hip")
def _ol_grid_group_size(group):
    def impl(group):
        nx, ny, nz = hip.gridsize(3)
        return nx * ny * nz

    return impl


@overload_method(GridGroupType, "thread_rank", target="hip")
def _ol_grid_group_thread_rank(group):
    # Block-major, like HIP and CUDA: the threads of a block are
    # contiguous, and blocks follow each other in x, y, z order.
    def impl(group):
        block_rank = hip.blockIdx.x + hip.gridDim.x * (
            hip.blockIdx.y + hip.gridDim.y * hip.blockIdx.z
        )
        block_size = hip.blockDim.x * hip.blockDim.y * hip.blockDim.z
        local_rank = hip.threadIdx.x + hip.blockDim.x * (
            hip.threadIdx.y + hip.blockDim.y * hip.threadIdx.z
        )
        return block_rank * block_size + local_rank

    return impl


@overload_method(ThreadBlockGroupType, "sync", target="hip")
def _ol_thread_block_group_sync(group):
    def impl(group):
        hip.syncthreads()

    return impl


@overload_method(ThreadBlockGroupType, "size", target="hip")
def _ol_thread_block_group_size(group):
    def impl(group):
        return hip.blockDim.x * hip.blockDim.y * hip.blockDim.z

    return impl


@overload_method(ThreadBlockGroupType, "thread_rank", target="hip")
def _ol_thread_block_group_thread_rank(group):
    def impl(group):
        return hip.threadIdx.x + hip.blockDim.x * (
            hip.threadIdx.y + hip.blockDim.y * hip.threadIdx.z
        )

    return impl
