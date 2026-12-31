# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

"""Dumps of what the HIP device library machinery produced.

What a Numba HIP program may call is decided at import time, by parsing
the HIP C++ of `~.hipextensions` and mapping each device function onto a
Numba signature. The routines here write that outcome out: `stubs_rst`
as a documentation page, `device_lib_llvm` as the LLVM the stubs are
lowered to.

The public entry points are `numba.hip.dump_stubs_rst` and
`numba.hip.dump_device_lib_llvm`.
"""

from numba.core import types
from numba.hip import amdgpu
from numba.hip.typing_lowering import hipdevicelib as _devicelib
from rocm.version import HIP_VERSION_TUPLE, ROCM_VERSION_TUPLE

from .hipdevicelib import PtrParmRule

# The license header every page under 'docs_src' carries.
_RST_LICENSE = """\
.. MIT License
..
.. Copyright (c) 2026 Advanced Micro Devices, Inc.
..
.. Permission is hereby granted, free of charge, to any person obtaining a copy
.. of this software and associated documentation files (the "Software"), to deal
.. in the Software without restriction, including without limitation the rights
.. to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
.. copies of the Software, and to permit persons to whom the Software is
.. furnished to do so, subject to the following conditions:
..
.. The above copyright notice and this permission notice shall be included in all
.. copies or substantial portions of the Software.
..
.. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
.. IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
.. FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
.. AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
.. LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
.. OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
.. SOFTWARE.

"""

# How a pointer parameter is exposed to Python, in words.
_PTR_PARM_WORDS = {
    PtrParmRule.OUT_SCALAR: "returned",
    PtrParmRule.ARRAY_INDEX: "array and index",
    PtrParmRule.ARRAY_FIRST_ELEMENT: "array, first element",
}

__all__ = [
    "device_lib_llvm",
    "stubs_rst",
]


def device_lib_llvm(amdgpu_arch: str, as_ir: bool = True):
    """The device library's LLVM content for one AMD GPU architecture.

    Note:
        Needs no GPU: an architecture that `numba.hip.amdgpu.ISA_INFOS`
        knows is enough, the bitcode is compiled for it on the host.

    Args:
        amdgpu_arch (`str`):
            An AMD GPU arch identifier such as ``gfx90a`` or ``gfx942``,
            optionally with target features appended after a ``:``.
        as_ir (`bool`):
            Convert the bitcode to human-readable LLVM IR.
            Defaults to ``True``.

    Returns:
        `str` or `bytes`: The LLVM IR, or the LLVM bitcode if
        ``as_ir`` is ``False``.
    """
    bitcode = _devicelib.get_llvm_bc(amdgpu_arch)
    if not as_ir:
        return bitcode
    llvm_ir = amdgpu.to_ir_from_bc(bitcode)
    if isinstance(llvm_ir, bytes):
        return llvm_ir.decode("utf-8")
    return llvm_ir


def stubs_rst() -> str:
    """The device library stub overview as reStructuredText.

    One table row per stub, holding every overloaded variant of its
    device function, callable or not.
    """
    stubs = _collect_stubs()
    return _preamble(stubs) + _table(stubs)


def _walk(name: str, stub):
    """Yields ``(dotted name, stub)`` for 'stub' and all its children."""
    yield name, stub
    for child_name, child in stub.get_children():
        yield from _walk(f"{name}.{child_name}", child)


def _collect_stubs():
    """Every device library stub, by dotted name.

    Note:
        The hand-written stubs of `~.numba.hip.typing_lowering.hip`,
        such as ``threadIdx``, are not device functions and stay out.
    """
    stubs = {}
    for registered in (_devicelib.thestubs, _devicelib.unsupported_stubs):
        for name, stub in registered.items():
            stubs.update(_walk(name, stub))
    return sorted(stubs.items())


def _count_variants(stubs):
    """Counts the callable and the rejected device function variants."""
    records = [
        record
        for _, stub in stubs
        for record in getattr(stub, "_device_funs_", ())
    ]
    rejected = sum(1 for record in records if record.skipped)
    return len(records) - rejected, rejected


def _literal(text: str) -> str:
    return f"``{text}``"


def _format_type(numba_type) -> str:
    """An array as ``dtype[:]``, every other type as Numba spells it."""
    if isinstance(numba_type, types.Array):
        return f"{numba_type.dtype}[:]"
    return str(numba_type)


def _format_signature(signature) -> str:
    arguments = ", ".join(_format_type(arg) for arg in signature.args)
    # Numba spells 'types.void' as 'none', which next to a C signature
    # reads like a value.
    returned = (
        "void"
        if signature.return_type == types.void
        else _format_type(signature.return_type)
    )
    return f"({arguments}) -> {returned}"


def _format_c_signature(record) -> str:
    return f"{record.result_type} {record.displayname}"


def _format_ptr_parms(record) -> str:
    """How the pointer parameters of one variant reach Python."""
    if record.parm_rules is None:
        return "unknown"  # the parameters were never mapped
    rules = [
        f"{index}: {_PTR_PARM_WORDS[rule]}"
        for index, rule in enumerate(record.parm_rules)
        if rule is not None
    ]
    return ", ".join(rules) if rules else "none"


def _cell(lines) -> str:
    """One `list-table` cell, as a line block if it has several lines.

    A line block keeps the variants of a stub aligned across the
    columns: line N of one column belongs to line N of the next.
    """
    lines = list(lines)
    if len(lines) == 1:
        return lines[0]
    return "| " + "\n       | ".join(lines)


def _row(*cells) -> str:
    """One `list-table` row."""
    return "   * - " + "\n     - ".join(cells) + "\n"


def _preamble(stubs) -> str:
    hip_version = ".".join(str(part) for part in HIP_VERSION_TUPLE[:3])
    rocm_version = ".".join(str(part) for part in ROCM_VERSION_TUPLE[:3])
    n_callable, n_rejected = _count_variants(stubs)
    not_callable = sum(1 for _, stub in stubs if not stub.is_supported())
    return (
        _RST_LICENSE
        + ".. NOTE: Generated by ci/docs/generate-numba-hip-stub-overview.sh.\n"
        ".. Do not edit; regenerate instead.\n"
        "\n"
        ".. _numba_hip_device_functions:\n"
        "\n"
        "Numba HIP Device Functions\n"
        "==========================\n"
        "\n"
        "This page lists every HIP device function Numba HIP exposes,\n"
        "as derived from the HIP device library of\n"
        f"HIP {hip_version} (ROCm {rocm_version}).\n"
        "``numba.hip.dump_stubs_rst`` generates it from the registered\n"
        "stubs, so it describes the ROCm that generated it and no\n"
        "other.\n"
        "\n"
        "Numba HIP parses the HIP C++ device functions and maps each\n"
        "overloaded variant onto a Numba signature. One row per stub\n"
        "below, holding all of its variants: where a cell has several\n"
        "lines, the lines belong together across the columns, so the\n"
        "second signature is the second C function's.\n"
        "\n"
        "A variant whose C types have no Numba counterpart is rejected,\n"
        "and its row says so in place of the signature. A stub whose\n"
        "every variant was rejected is marked *not callable*; it exists\n"
        "because the C function exists.\n"
        "\n"
        "Array arguments appear as ``dtype[:]``, which states the common\n"
        "case: the typing accepts any dimensionality and layout, and the\n"
        "index that follows is an integer or a tuple of integers.\n"
        "\n"
        f"* {len(stubs)} stubs, {not_callable} of them not callable\n"
        f"* {n_callable} callable device function variants\n"
        f"* {n_rejected} rejected variants\n"
        "\n"
        "The hand-written stubs such as ``threadIdx``, ``shared`` and the\n"
        "vector types are no device functions and are documented in\n"
        ":ref:`numba_hip`.\n"
        "\n"
    )


def _stub_cell(name, stub) -> str:
    """The stub's dotted name, marked if nothing about it is callable."""
    if stub.is_supported():
        return _cell([_literal(name)])
    return _cell([_literal(name), "*not callable*"])


def _signature_line(record) -> str:
    """The variant's Numba signature, or why it has none."""
    if record.signature is None:
        return f"*{record.skipped}*"
    return _literal(_format_signature(record.signature))


def _table(stubs) -> str:
    rst = (
        ".. list-table::\n"
        "   :header-rows: 1\n"
        "   :widths: 18 34 14 34\n"
        "\n"
        "   * - Stub\n"
        "     - Numba signature\n"
        "     - Pointer parameters\n"
        "     - C function\n"
    )
    for name, stub in stubs:
        records = getattr(stub, "_device_funs_", ())
        if not records:
            continue  # a namespace such as 'atomic', see its children
        rst += _row(
            _stub_cell(name, stub),
            _cell(_signature_line(record) for record in records),
            _cell(_format_ptr_parms(record) for record in records),
            _cell(_literal(_format_c_signature(record)) for record in records),
        )
    return rst
