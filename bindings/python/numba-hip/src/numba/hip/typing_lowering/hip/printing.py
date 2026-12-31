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

"""Printing from inside a kernel.

HIP's device printf is a hostcall: a message is opened, each piece is
appended in turn threading a descriptor through, and the append flagged
last is what sends it. Strings go in as bytes rather than as pointers,
so a ``%s`` never has the host dereference device memory.

`~.hipdevicelib.hipextensions` wraps the three OCKL entry points. This
module decides what to append, both for `print` and for `numba.hip.printf`.
"""

from functools import singledispatch

from llvmlite import ir
from numba.core import cgutils, types
from numba.core.errors import RequireLiteralValue
from numba.core.typing.templates import AbstractTemplate, signature

from numba.hip.typing_lowering.registries import impl_registry, typing_registry

lower = impl_registry.lower
register_global = typing_registry.register_global

_I32 = ir.IntType(32)
_I64 = ir.IntType(64)
_CHARPTR = ir.PointerType(ir.IntType(8))

# How HIP's printf takes a piece of a message: either eight bytes of
# argument, or a run of string bytes.
_ARG = "arg"
_STR = "str"


def _declare(module, name, argtypes):
    """Declare one of the printf wrappers the device library carries."""
    fnty = ir.FunctionType(_I64, argtypes)
    return cgutils.get_or_insert_function(module, fnty, name)


def string_piece(context, builder, text: str):
    """A piece carrying `text`.

    The length OCKL wants counts the terminator, which
    `insert_string_const_addrspace` appends.
    """
    ptr = context.insert_string_const_addrspace(builder, text)
    return (_STR, ptr, _I64(len(text.encode("utf-8")) + 1))


def arg_piece(context, builder, ty, val):
    """A piece carrying `val`, widened to the eight bytes printf reads.

    Integers widen in their own domain, floats become a ``double``,
    matching what every C printf expects of a variadic argument.
    """
    if isinstance(ty, types.Float):
        as_double = context.cast(builder, val, ty, types.float64)
        return (_ARG, builder.bitcast(as_double, _I64))
    dsttype = types.uint64 if ty in types.unsigned_domain else types.int64
    return (_ARG, context.cast(builder, val, ty, dsttype))


def emit_message(context, builder, pieces):
    """Emit the hostcall that sends `pieces` as one printf message."""
    module = builder.module
    msg = builder.call(_declare(module, "NUMBA_HIP_PRINTF_BEGIN", ()), ())
    for i, piece in enumerate(pieces):
        is_last = _I32(int(i == len(pieces) - 1))
        if piece[0] == _STR:
            _, ptr, length = piece
            append = _declare(
                module,
                "NUMBA_HIP_PRINTF_APPEND_STRING",
                (_I64, _CHARPTR, _I64, _I32),
            )
            arguments = (msg, ptr, length, is_last)
        else:
            append = _declare(
                module, "NUMBA_HIP_PRINTF_APPEND_ARG", (_I64, _I64, _I32)
            )
            arguments = (msg, piece[1], is_last)
        msg = builder.call(append, arguments)
    return msg


@singledispatch
def print_item(ty, context, builder, val):
    """Render one value of Numba type `ty` the way Python prints it.

    Returns the format fragment that renders it and the pieces that
    carry it, which `~.emit_message` appends.
    """
    raise NotImplementedError(
        "printing unimplemented for values of type %s" % (ty,)
    )


@print_item.register(types.Integer)
@print_item.register(types.IntegerLiteral)
def _integer_item(ty, context, builder, val):
    fragment = "%llu" if ty in types.unsigned_domain else "%lld"
    return fragment, [arg_piece(context, builder, ty, val)]


@print_item.register(types.Float)
def _float_item(ty, context, builder, val):
    return "%f", [arg_piece(context, builder, ty, val)]


@print_item.register(types.StringLiteral)
def _string_item(ty, context, builder, val):
    assert isinstance(ty.literal_value, str)  # ensured by lowering
    return "%s", [string_piece(context, builder, ty.literal_value)]


@print_item.register(types.Boolean)
@print_item.register(types.BooleanLiteral)
def _boolean_item(ty, context, builder, val):
    """Render a bool as Python spells it, not as C does.

    `printf` has no bool, so both spellings are appended as bytes and
    the device picks between them.
    """
    taken = cgutils.as_bool_bit(builder, val)
    true = context.insert_string_const_addrspace(builder, "True")
    false = context.insert_string_const_addrspace(builder, "False")
    return "%s", [
        (
            _STR,
            builder.select(taken, true, false),
            builder.select(
                taken, _I64(len("True") + 1), _I64(len("False") + 1)
            ),
        )
    ]


@lower(print, types.VarArg(types.Any))
def print_varargs(context, builder, sig, args):
    """Lower `print` to one printf message.

    Note:
        Numba CUDA caps this at 32 items, because CUDA's `vprintf` takes
        a single buffer of arguments. HIP appends a piece at a time, so
        there is nothing to cap.
    """
    fragments = []
    pieces = []
    for argtype, argval in zip(sig.args, args):
        fragment, argpieces = print_item(argtype, context, builder, argval)
        fragments.append(fragment)
        pieces.extend(argpieces)
    fmt = string_piece(context, builder, " ".join(fragments) + "\n")
    emit_message(context, builder, [fmt] + pieces)
    return context.get_dummy_value()


def printf(fmt, *args):
    """printf(fmt, *args)

    Print from inside a kernel against an explicit format string, which
    is what `print` cannot give: a field width, a precision, or
    hexadecimal.

    *fmt* has to be a literal string. HIP appends the format as bytes
    and wants its length, which a runtime string cannot supply without
    walking it on the device.

    Arguments are passed as C passes them, so a bool prints as ``0`` or
    ``1`` under ``%d`` where `print` renders it as ``True``. A literal
    string argument goes in as bytes under ``%s``.

    Nothing is returned. C's ``printf`` returns a character count; HIP's
    returns a message descriptor, which is not one.

    Example usage::

        hip.printf("thread %3d: %8.3f\\n", hip.grid(1), value)

    Note:
        The format is not checked against the arguments. A mismatch is
        as wrong here as it is in C.
    """
    raise NotImplementedError("printf cannot be called from host code")


@register_global(printf)
class _Printf(AbstractTemplate):
    # The format has to reach `~.printf_varargs` as a literal, so that
    # its length is known without walking it on the device.
    prefer_literal = True

    def generic(self, args, kws):
        assert not kws
        if not args:
            raise TypeError("printf() takes a format string")
        if not isinstance(args[0], types.StringLiteral):
            raise RequireLiteralValue(args[0])
        return signature(types.none, *args)


@lower(printf, types.VarArg(types.Any))
def printf_varargs(context, builder, sig, args):
    """Lower `printf` to one printf message, format and all."""
    fmt = sig.args[0].literal_value
    pieces = [string_piece(context, builder, fmt)]
    for argtype, argval in zip(sig.args[1:], args[1:]):
        if isinstance(argtype, types.StringLiteral):
            pieces.append(
                string_piece(context, builder, argtype.literal_value)
            )
        else:
            pieces.append(arg_piece(context, builder, argtype, argval))
    emit_message(context, builder, pieces)
    return context.get_dummy_value()
