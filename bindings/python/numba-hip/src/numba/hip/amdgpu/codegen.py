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

__author__ = "Advanced Micro Devices, Inc."

"""Code generation with an LLVM AMDGPU target machine.

The functions `~.compile_bc`, `~.compile_bc_to_hsa`, and `~.compile_hsa`
together with the flags `~.has_compile_bc`, `~.has_compile_bc_to_hsa`, and
`~.has_compile_hsa` mirror the code generation API of
`numba.hip.amdgpu.comgr`. They have the same signatures and return the
same tuples, so either module can serve as code generation backend (see
`numba.hip.hipconfig.CODEGEN_BACKEND`). Here, an
`~.targetmachine.AMDGPUTargetMachine` optimizes the module and generates the
code; only the final link of the relocatable object to an executable goes
through AMD COMGR.
"""

import re

from rocm.bindings.llvm.c.core import LLVMContextCreate, LLVMContextDispose

from . import offload
from .cleanup import _internalize
from .comgr import link_relocatable_to_executable
from .io import _get_module_in_context
from .targetmachine import TRIPLE, AMDGPUTargetMachine

has_compile_bc = True
has_compile_bc_to_hsa = True
has_compile_hsa = False

_ISA_PREFIX = f"{TRIPLE}--"
_OPT_LEVEL = re.compile(r"-O([0-3])")


def _split_isa_name(isa_name):  # type: (str|bytes) -> str
    """Returns the AMD GPU target ID of an ISA name.

    Example:
        ``"amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-"`` gives
        ``"gfx90a:sramecc+:xnack-"``.

    Raises:
        `ValueError`: If the result is no valid AMD GPU target ID.
    """
    if isinstance(isa_name, (bytes, bytearray)):
        isa_name = isa_name.decode("utf-8")
    if isa_name.startswith(_ISA_PREFIX):
        isa_name = isa_name[len(_ISA_PREFIX) :]
    offload.parse_amdgpu_target_id(isa_name)
    return isa_name


def _opt_level(opts, default):  # type: (list[str|bytes], int) -> int
    """Returns the level of the last ``-O0`` to ``-O3`` option in ``opts``.

    Raises:
        `ValueError`: For any other option, which this backend cannot apply.
    """
    level = default
    for opt in opts:
        if isinstance(opt, (bytes, bytearray)):
            opt = opt.decode("utf-8")
        match = _OPT_LEVEL.fullmatch(opt)
        if not match:
            raise ValueError(
                f"option {opt!r} is not supported by the LLVM codegen backend,"
                " which only accepts -O0, -O1, -O2, and -O3"
            )
        level = int(match.group(1))
    return level


def _check_bc_kind(bc_kind):
    if bc_kind == "BC_BUNDLE":
        raise NotImplementedError(
            "the LLVM codegen backend does not support bc_kind 'BC_BUNDLE'"
        )
    if bc_kind != "BC":
        raise ValueError(
            "Argument 'bc_kind' must be either 'BC' or 'BC_BUNDLE'"
        )


def _optimize_and_emit(ir_or_bc, isa_name, level, file_type):
    """Optimizes at ``-O<level>`` and emits code; returns the code and a log.

    Note:
        Like AMD COMGR, only optimizing pipelines for code objects
        internalize symbols; assembly keeps device functions without kernels.
    """
    target_id = _split_isa_name(isa_name)
    target_machine = AMDGPUTargetMachine(target_id, level)
    internalize = bool(level) and file_type == "object"
    passes = (
        f"globaldce,default<O{level}>" if internalize else f"default<O{level}>"
    )
    context = LLVMContextCreate()
    try:
        (mod,) = _get_module_in_context(context, ir_or_bc)
        if internalize:
            _internalize(mod)
        target_machine.optimize_module(mod, passes=passes)
        result = target_machine.emit_to_memory(mod, file_type=file_type)
    finally:
        LLVMContextDispose(context)
    log = (
        f"[amdgpu] target ID: {target_id}, codegen level: {level}\n"
        f"[amdgpu] passes: {passes}\n"
        f"[amdgpu] emitted {file_type}: {len(result)} bytes"
    )
    return result, log


def compile_bc(
    ir_or_bc,  # type: str|bytes
    isa_name,  # type: str|bytes
    bc_kind="BC",  # type: str
    extra_opts=[],  # type: list[str|bytes]
    default_opts=["-O3"],  # type: list[str|bytes]
    logging=False,  # type: bool
):  # type: (...) -> tuple[bytes, str|None, str|None]
    """Compile LLVM BC/IR to an AMD GPU code object.

    Same signature and result as `numba.hip.amdgpu.comgr.compile_bc`.
    Optimizes with the ``default<On>`` pass pipeline and generates a
    relocatable object at code generation level ``n``, which AMD COMGR then
    links to an executable.

    Args:
        ir_or_bc (`str` or Python buffer such as `bytes`):
            The input as bytes or str.
        isa_name (`str` or Python buffer such as `bytes`):
            ISA name, e.g. ``amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-``.
        bc_kind (`str`, optional):
            Only ``"BC"`` is supported. Defaults to ``"BC"``.
        extra_opts (`list` of `str` or Python buffer such as `bytes`):
            Options appended to ``default_opts``. Defaults to ``[]``.
        default_opts (`list` of `str` or Python buffer such as `bytes`):
            Default options. Defaults to ``["-O3"]``.
        logging (bool):
            Return a log of the steps. Defaults to ``False``.

    Returns:
        `tuple`:
            1. `bytes`: The AMD GPU code object in ELF format.
            2. `str` or `None`: The log output if logging was specified.
            3. `None`: This backend produces no diagnostics.

    Raises:
        `ValueError`: For an option other than ``-O0`` to ``-O3``.
        `RuntimeError`: If code generation or linking fails.
    """
    _check_bc_kind(bc_kind)
    level = _opt_level(list(default_opts) + list(extra_opts), 3)
    obj, log = _optimize_and_emit(ir_or_bc, isa_name, level, "object")
    (exe, link_log, _) = link_relocatable_to_executable(
        obj, isa_name, logging=logging
    )
    if not logging:
        return exe, None, None
    return exe, "\n---".join(e for e in (log, link_log) if e), None


def compile_bc_to_hsa(
    source,  # type: str|bytes
    isa_name,  # type: str|bytes
    bc_kind="BC",  # type: str|bytes
    extra_opts=[],  # type: list[str|bytes]
    logging=False,  # type: bool
):  # type: (...) -> tuple[bytes, str|None, str|None]
    """Translate LLVM IR/BC to AMD GPU HSA assembly.

    Same signature and result as `numba.hip.amdgpu.comgr.compile_bc_to_hsa`.
    Like AMD COMGR, it applies ``-O0`` unless ``extra_opts`` specify a level.

    Args:
        source (`str` or Python buffer such as `bytes`):
            The input as bytes or str.
        isa_name (`str` or Python buffer such as `bytes`):
            ISA name, e.g. ``amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-``.
        bc_kind (`str`, optional):
            Only ``"BC"`` is supported. Defaults to ``"BC"``.
        extra_opts (`list` of `str` or Python buffer such as `bytes`):
            ``-O0`` to ``-O3``. Defaults to ``[]``.
        logging (`bool`, optional):
            Return a log of the steps. Defaults to ``False``.

    Returns:
        `tuple`:
            1. `bytes`: The AMD GPU HSA assembly.
            2. `str` or `None`: The log output if logging was specified.
            3. `None`: This backend produces no diagnostics.

    Raises:
        `ValueError`: For an option other than ``-O0`` to ``-O3``.
        `RuntimeError`: If code generation fails.
    """
    _check_bc_kind(bc_kind)
    level = _opt_level(extra_opts, 0)
    hsa, log = _optimize_and_emit(source, isa_name, level, "assembly")
    return hsa, (log if logging else None), None


def compile_hsa(
    hsa,  # type: str|bytes
    isa_name,  # type: str|bytes
    extra_opts=[],  # type: list[str|bytes]
    default_opts=[],  # type: list[str|bytes]
    logging=False,  # type: bool
):  # type: (...) -> tuple[bytes, str|None, str|None]
    """Not supported: the LLVM C API has no assembler entry point.

    Same signature as `numba.hip.amdgpu.comgr.compile_hsa`.
    Check `~.has_compile_hsa` before calling.

    Raises:
        `NotImplementedError`: Always.
    """
    raise NotImplementedError(
        "the LLVM codegen backend cannot assemble HSA assembly"
    )


__all__ = [
    "compile_bc",
    "compile_bc_to_hsa",
    "compile_hsa",
    "has_compile_bc",
    "has_compile_bc_to_hsa",
    "has_compile_hsa",
]
