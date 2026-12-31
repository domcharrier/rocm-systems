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

"""Removal of unused functions and globals from AMDGPU kernel modules."""

from rocm.bindings.llvm.c.core import (
    LLVMCallConv,
    LLVMContextCreate,
    LLVMContextDispose,
    LLVMGetFirstFunction,
    LLVMGetFirstGlobal,
    LLVMGetFirstUse,
    LLVMGetFunctionCallConv,
    LLVMGetLinkage,
    LLVMGetNextFunction,
    LLVMGetNextGlobal,
    LLVMGetValueName2,
    LLVMGetVisibility,
    LLVMIsDeclaration,
    LLVMLinkage,
    LLVMSetLinkage,
    LLVMSetVisibility,
    LLVMVisibility,
)
from rocm.bindings.llvm.c.types import LLVMOpaqueModule

from .io import _get_module_in_context, _to_bc, _to_ir
from .targetmachine import AMDGPUTargetMachine


def _llvm_value_name_as_str(llvm_value):  # type: (LLVMOpaqueValue) -> str
    """Gets LLVM value's name as Python 'str'."""
    name_cstr = LLVMGetValueName2(llvm_value)[0]
    if name_cstr:
        return bytes(name_cstr).decode()
    return None


def iter_functions(mod):
    """Yields ``(function, name)`` for every function in ``mod``.

    Declarations are included. ``name`` is `None` for an unnamed function.
    """
    fn = LLVMGetFirstFunction(mod)  # a value type
    while fn:
        yield (fn, _llvm_value_name_as_str(fn))
        fn = LLVMGetNextFunction(fn)


def _hide_device_functions(mod):  # type: (LLVMOpaqueModule) -> None
    """Makes every defined function that is not a kernel hidden and private.

    Kernels are functions with the `amdgpu_kernel` calling convention,
    which must have protected visibility. Hidden, private functions do not
    appear as symbols in code objects or AMD GPU HSA assembly, and
    ``globaldce`` can remove them once no kernel references them.

    Warning:
        Side effects: Visibility and linkage of functions
        in input argument 'mod' is modified ('hidden', 'private').
    """
    for fn, _ in iter_functions(mod):
        call_conv = LLVMGetFunctionCallConv(fn)
        if call_conv == LLVMCallConv.LLVMAMDGPUKERNELCallConv:
            if LLVMGetVisibility(fn) != LLVMVisibility.LLVMProtectedVisibility:
                raise ValueError(
                    f"kernel '{_llvm_value_name_as_str(fn)}' must have"
                    " protected visibility"
                )
        elif LLVMIsDeclaration(fn) == 0:
            LLVMSetVisibility(fn, LLVMVisibility.LLVMHiddenVisibility)
            LLVMSetLinkage(fn, LLVMLinkage.LLVMPrivateLinkage)


_LOCAL_LINKAGES = (
    LLVMLinkage.LLVMInternalLinkage,
    LLVMLinkage.LLVMPrivateLinkage,
)


def _must_preserve(value, is_function):
    name = _llvm_value_name_as_str(value) or ""
    if LLVMIsDeclaration(value) or name.startswith("llvm."):
        return True
    if is_function:
        return LLVMGetFunctionCallConv(
            value
        ) == LLVMCallConv.LLVMAMDGPUKERNELCallConv or name.startswith(
            ("__asan_", "__sanitizer_")
        )
    return LLVMGetFirstUse(value) is not None


def _internalize(mod):  # type: (LLVMOpaqueModule) -> None
    """Gives internal linkage to every definition that no one must see.

    Applies the rule of LLVM's ``-amdgpu-internalize-symbols`` option, which
    AMD COMGR enables: kernels, declarations, sanitizer functions, and used
    global variables keep their linkage. Like LLVM's internalize pass, it
    skips intrinsic globals such as ``llvm.compiler.used``. Without it,
    unused globals with
    external linkage, such as Numba's environment globals, would remain
    symbols of the code object.

    The LLVM backend calls it before it optimizes a code object, on a module
    that `~.clean_up_kernel_module` has already cleaned up. There,
    `_hide_device_functions` only privatizes defined device functions, so
    that ``globaldce`` keeps every global the host may read. This function
    also internalizes the globals that nothing uses, so that the code object
    does not export them.
    """
    for first, next_, is_function in (
        (LLVMGetFirstFunction, LLVMGetNextFunction, True),
        (LLVMGetFirstGlobal, LLVMGetNextGlobal, False),
    ):
        value = first(mod)
        while value:
            if LLVMGetLinkage(value) not in _LOCAL_LINKAGES and not (
                _must_preserve(value, is_function)
            ):
                LLVMSetLinkage(value, LLVMLinkage.LLVMInternalLinkage)
            value = next_(value)


def clean_up_kernel_module(
    mod, amdgpu_arch: str, mod_len: int = -1, to_bc: bool = False
):
    """Removes all functions and globals that no kernel references.

    Changes the visibility of all defined functions that are not kernels to
    'hidden' and their linkage to 'private', then runs LLVM's ``globaldce``
    pass. Functions and globals that a kernel reaches directly, through
    other functions, or through aliases are kept; everything else is removed.

    Globals are not made private, so a global with external linkage always
    survives, even if no kernel references it. The host reads such globals
    back, e.g. ``__errcode__`` of a ``debug=True`` kernel.

    Note:
        `amdgpu_kernel` functions must have protected visibility.

    Args:
        mod (UTF-8 `str`, or implementor of the Python buffer protocol such as
            `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
            Either a buffer that contains LLVM IR or LLVM BC or an instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        amdgpu_arch (`str`):
            AMD GPU target ID, e.g. ``gfx90a:sramecc+:xnack-``, whose target
            machine runs the pass.
        mod_len (`int`, optional):
            Length of the LLVM IR buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(mod)``.
            Defaults to ``-1``. Not used at all if ``mod`` is an instance of
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        to_bc (`bool`, optional):
            Return LLVM bitcode (True) or LLVM IR (False).
            Defaults to False.

    Returns:
        `bytes`: The cleaned-up module as LLVM bitcode or LLVM IR.
        An `rocm.bindings.llvm.c.types.LLVMOpaqueModule` input is also
        modified in place.

    Raises:
        ValueError: If a kernel does not have protected visibility.
    """

    def clean_module_(mod, to_bc):  # type: (LLVMOpaqueModule, bool) -> bytes
        _hide_device_functions(mod)
        AMDGPUTargetMachine(amdgpu_arch).optimize_module(
            mod, passes="globaldce"
        )
        return _to_bc(mod) if to_bc else _to_ir(mod)

    if isinstance(mod, LLVMOpaqueModule):
        return clean_module_(mod, to_bc)
    else:
        context = LLVMContextCreate()
        try:
            (llvm_mod,) = _get_module_in_context(context, mod, mod_len)
            return clean_module_(llvm_mod, to_bc)
        finally:
            # NOTE: module seems to be owned by context
            LLVMContextDispose(context)
