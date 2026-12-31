# Copyright (c) 2012, Anaconda, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
# Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# MIT License
#
# Modifications Copyright (C) 2023-2024 Advanced Micro Devices, Inc. All rights reserved.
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

"""Typing declarations for HIP types such as dim3 and arrays in GPU address spaces.

Note:
    This module is derived from `numba/cuda/cudadecl.py`.
TODO:
    Support cooperative groups.

Attributes:
    typing_registry (`numba.core.typing.templates.Registry`):
        A registry of typing declarations. The registry stores such declarations
        for functions, attributes and globals.
"""

import operator

from numba.core import types
from numba.core.typeconv import Conversion
from numba.core.typing.npydecl import (
    parse_dtype,
    parse_shape,
    register_number_classes,
)
from numba.core.typing.templates import (
    AbstractTemplate,
    AttributeTemplate,
    CallableTemplate,
    signature,
)

from numba.hip.typing_lowering.registries import typing_registry

#: from numba.hip.types import dim3, grid_group
from numba.hip.typing_lowering.types import dim3

from . import hipstubs

register = typing_registry.register
register_attr = typing_registry.register_attr
register_global = typing_registry.register_global

register_number_classes(register_global)

# -----------------------------------------------------------------------------
# Half precision
# -----------------------------------------------------------------------------

#: Conversions a non-half operand may undergo to meet a half one. An unsafe
#: conversion is left to numba core, which widens both operands instead.
_FP16_CONVERSIONS = (Conversion.exact, Conversion.promote, Conversion.safe)

#: Operators AMDGCN has a half instruction for, with the type of their result.
_FP16_OPERATORS = (
    (operator.add, types.float16),
    (operator.iadd, types.float16),
    (operator.sub, types.float16),
    (operator.isub, types.float16),
    (operator.mul, types.float16),
    (operator.imul, types.float16),
    (operator.truediv, types.float16),
    (operator.itruediv, types.float16),
    (operator.eq, types.b1),
    (operator.ne, types.b1),
    (operator.lt, types.b1),
    (operator.le, types.b1),
    (operator.gt, types.b1),
    (operator.ge, types.b1),
)


def _register_fp16_operator(op, result):
    """Types 'op' natively when a float16 meets a convertible operand.

    Note:
        An `AbstractTemplate` rather than a `ConcreteTemplate`, because a
        concrete one lets an earlier float32 case win and widen both
        operands, which numba tracks as its issue 7863.
    """

    @register_global(op)
    class Hip_fp16_operator(AbstractTemplate):
        key = op

        def generic(self, args, kws):
            assert not kws
            if len(args) != 2 or types.float16 not in args:
                return
            other = args[1] if args[0] == types.float16 else args[0]
            if (
                self.context.can_convert(other, types.float16)
                in _FP16_CONVERSIONS
            ):
                return signature(result, types.float16, types.float16)

    return Hip_fp16_operator


for _op, _result in _FP16_OPERATORS:
    _register_fp16_operator(_op, _result)


@register_attr
class Dim3_attrs(AttributeTemplate):
    key = dim3

    def resolve_x(self, mod):
        return types.int32

    def resolve_y(self, mod):
        return types.int32

    def resolve_z(self, mod):
        return types.int32


class Hip_array_decl(CallableTemplate):
    def generic(self):
        def typer(shape, dtype):
            # Only integer literals and tuples of integer literals are valid
            # shapes
            if isinstance(shape, types.Integer):
                if not isinstance(shape, types.IntegerLiteral):
                    return None
            elif isinstance(shape, (types.Tuple, types.UniTuple)):
                if any(
                    [not isinstance(s, types.IntegerLiteral) for s in shape]
                ):
                    return None
            else:
                return None

            ndim = parse_shape(shape)
            nb_dtype = parse_dtype(dtype)
            if nb_dtype is not None and ndim is not None:
                return types.Array(dtype=nb_dtype, ndim=ndim, layout="C")

        return typer


@register
class Hip_shared_array(Hip_array_decl):
    key = hipstubs.shared.array


@register
class Hip_local_array(Hip_array_decl):
    key = hipstubs.local.array


@register
class Hip_const_array_like(CallableTemplate):
    key = hipstubs.const.array_like

    def generic(self):
        def typer(ndarray):
            return ndarray

        return typer


@register_attr
class HipSharedModuleTemplate(AttributeTemplate):
    key = types.Module(hipstubs.shared)

    def resolve_array(self, mod):
        return types.Function(Hip_shared_array)


@register_attr
class HipConstModuleTemplate(AttributeTemplate):
    key = types.Module(hipstubs.const)

    def resolve_array_like(self, mod):
        return types.Function(Hip_const_array_like)


@register_attr
class HipLocalModuleTemplate(AttributeTemplate):
    key = types.Module(hipstubs.local)

    def resolve_array(self, mod):
        return types.Function(Hip_local_array)


# TODO cooperative groups
