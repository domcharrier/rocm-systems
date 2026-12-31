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

# flake8: noqa

__author__ = "Advanced Micro Devices, Inc."

"""Parsing, conversion and verification of LLVM IR and bitcode."""

import copy

from rocm.bindings.llvm.c.analysis import (
    LLVMVerifierFailureAction,
    LLVMVerifyModule,
)
from rocm.bindings.llvm.c.bitreader import LLVMGetBitcodeModuleInContext2
from rocm.bindings.llvm.c.bitwriter import LLVMWriteBitcodeToMemoryBuffer
from rocm.bindings.llvm.c.core import (
    LLVMContextCreate,
    LLVMContextDispose,
    LLVMCreateMemoryBufferWithMemoryRange,
    LLVMDisposeMemoryBuffer,
    LLVMDisposeMessage,
    LLVMDisposeModule,
    LLVMGetBufferSize,
    LLVMGetBufferStart,
    LLVMPrintModuleToString,
)
from rocm.bindings.llvm.c.irreader import LLVMParseIRInContext
from rocm.bindings.llvm.c.types import (
    LLVMOpaqueContext,
    LLVMOpaqueModule,
)


def llvm_check(status, message):
    """
    Note:
        Disposes message if status != 0 and it is a `~.CStr`.
    """
    if status != 0:
        if isinstance(message, str):
            msg_str = message
        else:
            msg_str = str(message)
            LLVMDisposeMessage(message)
        raise RuntimeError(f"{msg_str}")


def _parse_llvm_bc_in_context(
    context: LLVMOpaqueContext, bc, bc_len: int = -1
):
    """Parse LLVM bitcode in the given context.

    Args:

        bc (implementor of the Python buffer protocol such as `bytes`):
            Buffer that contains LLVM BC.
        bc_len (`int`):
            Length of the LLVM BC buffer.

    Returns:
        `tuple`:
            A `tuple` of size 4 that contains in that order:

            * status (`int`) - 0 means success.
            * mod - the parse result, the LLVM module
            * message - an error message if status != 0.
            * buf - LLVM buffer that the caller needs to dispose.
    """
    if isinstance(bc, str):
        bc = bc.encode("utf-8")
    if bc_len is None or bc_len < 1:
        bc_len = len(bc)

    buf = LLVMCreateMemoryBufferWithMemoryRange(
        bc,
        bc_len,
        b"llvm-bc-buffer",
        0,
    )
    # (err_status, module, err_msg, buf)
    res = LLVMGetBitcodeModuleInContext2(context, buf)
    err_msg = "failed to parse LLVM BC buffer" if res[0] > 0 else None
    return (*res, err_msg, buf)


def _parse_llvm_ir_in_context(context, ir, ir_len: int = -1):
    """Parse both human-readable LLVM IR or LLVM bitcode.

    Note:
        Both formats human-readable LLVM IR LLVM assembly and
        LLVM bitcode are supported by routine
        `rocm.bindings.llvm.c.irreader.LLVMParseIRInContext`
        which is called by this function.

    Note:
        Always uses the global context.

    Args:
        ir (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`):
            Buffer that contains LLVM IR.
        ir_len (`int`, optional):
            Length of the LLVM IR buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(ir)``.
            Defaults to ``-1``.

    Returns:
        `tuple`:
            A `tuple` of size 5 that contains in that order:

            * status (`int`) - 0 means success.
            * mod - the parse result, the LLVM module
            * msg - an error message if status != 0.
            * ir_buf - LLVM buffer that the caller needs to dispose.
    """
    if isinstance(ir, str):
        ir = ir.encode("utf-8")
    if ir_len is None or ir_len < 1:
        ir_len = len(ir)

    buf = LLVMCreateMemoryBufferWithMemoryRange(
        ir,
        ir_len,
        b"llvm-ir-buffer",
        0,
    )
    # (status, mod, message)
    result = LLVMParseIRInContext(context, buf)
    return result


def _get_module_in_context(context: LLVMOpaqueContext, ir, ir_len: int = -1):
    """Load LLVM module from human-readable LLVM IR or LLVM bitcode.

    Args:
        ir (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`):
            Buffer that contains LLVM IR or LLVM BC.
        ir_len (`int`, optional):
            Length of the LLVM IR buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(ir)``.
            Defaults to ``-1``.
    Returns:
        `tuple`:
            A `tuple` ``(mod, )`` that contains (in that order):

            * mod - The loaded LLVM module.
    Note:
        Return list might need to be extended,
        hence the tuple result.
    See:
        _get_module_dispose_all
    """
    (status, mod, err_cstr) = _parse_llvm_ir_in_context(context, ir, ir_len)
    if status > 0:  # failure
        errmsg = err_cstr.decode("utf-8")
        LLVMDisposeMessage(err_cstr)
        if mod:
            LLVMDisposeModule(mod)
        # LLVMDisposeMemoryBuffer(ir_buf) mod seems to take ownership of the buffer # TODO(HIP/AMD) check memory
        raise ValueError(
            "input 'buf' seems to be neither valid LLVM bitcode nor LLVM assembly.\n\n"
            f"Reason: {errmsg}"
        )
    else:
        return (mod,)


def _to_ir(mod: LLVMOpaqueModule):
    """Convert this LLVM Module to IR, return a copy."""
    ir = LLVMPrintModuleToString(mod)
    result = copy.deepcopy(bytes(ir))  # copies into new buffer
    LLVMDisposeMessage(ir)
    return result


def _to_bc(mod: LLVMOpaqueModule):
    """Convert this LLVM Module to IR, return a copy."""
    bc_buf = LLVMWriteBitcodeToMemoryBuffer(mod)
    bc_buf_len = LLVMGetBufferSize(bc_buf)
    bc_ndbuffer = LLVMGetBufferStart(bc_buf).configure(
        _force=True, shape=(bc_buf_len,)
    )
    result = copy.deepcopy(bytes(bc_ndbuffer))  # copies into new buffer
    LLVMDisposeMemoryBuffer(bc_buf)
    return result


def to_ir_from_bc(bc, bc_len: int = -1):
    """LLVM bitcode as humand-readable LLVM assembly.

    Args:
        bcbuf (implementor of the Python buffer protocol such as `bytes`):
            Buffer that contains LLVM BC.
        bcbuf_len (`int`):
            Length of the LLVM BC buffer.
    """
    context = LLVMContextCreate()
    (status, mod, msg, _) = _parse_llvm_bc_in_context(context, bc, bc_len)
    llvm_check(status, msg)
    result = _to_ir(mod)
    LLVMDisposeModule(mod)
    # LLVMDisposeMemoryBuffer(_) # NOTE: module seems to have taken ownership
    LLVMContextDispose(context)
    return result


def to_bc_from_ir(ir, ir_len: int = -1):
    """Human-readable LLVM assembly or LLVM bitcode as LLVM bitcode.

    Args:
        ir (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`):
            Buffer that contains LLVM IR.
        ir_len (`int`, optional):
            Length of the LLVM IR buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(ir)``.
            Defaults to ``-1``.
    """
    context = LLVMContextCreate()
    (status, mod, msg) = _parse_llvm_ir_in_context(context, ir, ir_len)
    llvm_check(status, msg)  # disposes msg
    result = _to_bc(mod)
    LLVMDisposeModule(mod)
    # LLVMDisposeMemoryBuffer(ir_buf) mod seems to take ownership of the buffer # TODO(HIP/AMD) check memory ownership
    LLVMContextDispose(context)
    return result


def to_ir(mod, mod_len: int = -1):
    """Convert human-readable LLVM IR or LLVM bitcode to human-readable LLVM IR.

    Note:
        If the input is LLVM IR, this routine parses it and prints
        the resulting module to string (`bytes` to be exact).
        Hence, The result might look differently to the original input.

    Args:
        mod (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
            Either a buffer that contains LLVM IR or LLVM BC or an instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        mod_len (`int`, optional):
            Length of the buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(mod)``.
            Defaults to ``-1``. Not used at all if ``mod`` is an instance of
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
    Returns:
        `bytes`:
            Always returns the resulting buffer as `bytes` object.
            Always returns a copy.
    """
    if isinstance(mod, LLVMOpaqueModule):
        return _to_ir(mod)
    else:
        context = LLVMContextCreate()
        (mod,) = _get_module_in_context(context, mod, mod_len)
        result = _to_ir(mod)
        LLVMDisposeModule(mod)
        LLVMContextDispose(context)
        return result


def to_ir_fast(mod, mod_len: int = -1):
    """Convert human-readable LLVM IR or LLVM bitcode to human-readable LLVM IR.

    Fast version of `to_ir` that does not return a copy
    if the input is already human-readable LLVM assembly.
    This routines assumes that the input is human-readable
    IR if the first two bytes of the input 'mod' are not the
    ASCII chars "BC".

    Returns:
        `bytes`: Always returns the result as bytes.
    """
    try:
        if isinstance(mod, str):
            as_bytes = bytes(mod, encoding="utf-8")
        else:
            as_bytes = bytes(mod)
        if as_bytes[0:2] != b"BC":
            return as_bytes
    except TypeError:
        pass
    return to_ir(mod, mod_len)


def to_bc(mod, mod_len: int = -1):
    """Convert human-readable LLVM IR or LLVM bitcode to LLVM bitcode.

    Args:
        mod (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
            Either a buffer that contains LLVM IR or LLVM BC or an instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        mod_len (`int`, optional):
            Length of the buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(mod)``.
            Defaults to ``-1``. Not used at all if ``mod`` is an instance of
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
    Returns:
        `bytes`:
            Always returns the resulting buffer as `bytes` object.
            Always returns a copy.
    """
    if isinstance(mod, LLVMOpaqueModule):
        return _to_bc(mod)
    else:
        context = LLVMContextCreate()
        gm_res = _get_module_in_context(context, mod, mod_len)
        result = _to_bc(mod=gm_res[0])
        LLVMDisposeModule(*gm_res)
        LLVMContextDispose(context)
        return result


def to_bc_fast(mod, mod_len: int = -1):
    """Convert human-readable LLVM IR or LLVM bitcode to LLVM bitcode.

    Fast version of `to_bc` that does not return a copy
    if the input is already LLVM bitcode.
    This routines assumes that the input is LLVM bitcode
    if the first two bytes of the input 'mod' are the
    ASCII chars "BC".
    """
    try:
        if isinstance(mod, str):
            as_bytes = bytes(mod, encoding="utf-8")
        else:
            as_bytes = bytes(mod)
        if as_bytes[0:2] == b"BC":
            return as_bytes
    except TypeError:
        pass
    return to_bc(mod, mod_len)


def _verify(mod: LLVMOpaqueModule):
    """Raises `RuntimeError` if there are issues within the module."""
    retcode, err_cstr = LLVMVerifyModule(
        mod, LLVMVerifierFailureAction.LLVMReturnStatusAction
    )
    if retcode:
        if err_cstr:
            err = err_cstr.decode("utf-8")
            LLVMDisposeMessage(err_cstr)
            raise RuntimeError(err)
        else:
            raise RuntimeError()


def verify(mod, mod_len: int = -1):
    """Verifies the contents of an LLVM module.

    Args:
        mod (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
            Either a buffer that contains LLVM IR or LLVM BC or an instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        mod_len (`int`, optional):
            Length of the LLVM IR buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(mod)``.
            Defaults to ``-1``. Not used at all if ``mod`` is an instance of
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
    """
    if isinstance(mod, LLVMOpaqueModule):
        _verify(mod)
    else:
        context = LLVMContextCreate()
        gm_res = _get_module_in_context(context, mod, mod_len)
        _verify(mod=gm_res[0])
        LLVMDisposeModule(*gm_res)
        LLVMContextDispose(context)


class LLVMModuleWrapper:
    """Wrapper class for handling LLVM modules.

    Stores all input formats in serialized form (LLVM IR or BC).
    """

    def __init__(self, mod, mod_len: int = -1):
        """LLVM module wrapper.

        Args:
            context (`rocm.bindings.llvm.c.tpyes.LLVMOpaqueContext`):
                The LLVM context to create modules in.
            mod (`rocm.bindings.llvm.c.types.LLVMOpaqueModule`, `LLVMModuleWrapper`, or UTF-8 `str`, or Python buffer like `bytes`):
                An 'rocm.bindings.llvm.c.types.LLVMOpaqueModule', `LLVMModuleWrapper`, or a buffer that contains LLVM IR or LLVM BC.
                If you pass an `rocm.bindings.llvm.c.types.LLVMOpaqueModule`, then
                code content is serialized to BC.
            mod_len (`int`, optional):
                Length of the LLVM IR/BC buffer. Callers can specify numbers smaller than 1
                or ``None`` to indicate that the buffer length should be derived via ``len(ir)``.
                Defaults to ``-1``.
        Raises:
            KeyError: _description_
        """
        if isinstance(mod, LLVMModuleWrapper):
            self._bc_or_ir = mod.bc_or_ir
            self._bc_or_ir_len = len(self.bc_or_ir)
        elif isinstance(mod, LLVMOpaqueModule):
            self._bc_or_ir = to_bc(mod)
            self._bc_or_ir_len = len(self._bc_or_ir)
        else:
            self._bc_or_ir = mod
            self._bc_or_ir_len = mod_len

    def create_mod_in_context(self, context):
        """Lazily creates LLVM module if not already available."""
        gm_res = _get_module_in_context(
            context, self._bc_or_ir, self._bc_or_ir_len
        )
        mod = gm_res[0]
        return mod

    @property
    def ir(self) -> bytes:
        """Return human-readable LLVM IR if not already available."""
        return to_ir_fast(self._bc_or_ir)

    @property
    def bc(self) -> bytes:
        """Return LLVM BC if not already available."""
        return to_bc_fast(self._bc_or_ir)

    @property
    def bc_or_ir(self) -> bytes:
        """Lazily produces LLVM BC if not already LLVM BC/IR available."""
        if not self._bc_or_ir:
            return self._bc_or_ir
        return to_bc_fast(self._bc_or_ir)

    def __str__(self):
        return self.ir.decode(encoding="utf-8")

    def __dealloc__(self):
        if self._owner and self._mod:
            LLVMDisposeModule(self._mod)
