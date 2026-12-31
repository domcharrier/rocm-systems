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

"""Linking of LLVM modules and linkage of their functions."""

from rocm.bindings.llvm.c.core import (
    LLVMContextCreate,
    LLVMContextDispose,
    LLVMDisposeModule,
    LLVMIsDeclaration,
    LLVMLinkage,
    LLVMModuleCreateWithNameInContext,
    LLVMSetLinkage,
)
from rocm.bindings.llvm.c.linker import LLVMLinkModules2
from rocm.bindings.llvm.c.types import LLVMOpaqueModule

from .cleanup import iter_functions
from .io import (
    LLVMModuleWrapper,
    _get_module_in_context,
    _to_bc,
    _to_ir,
)


def link_modules(
    modules,
    to_bc: bool = True,
    name: str = "link-modules-result",
) -> bytes:
    """Links the LLVM modules in the list together.

    Note:
        The result of this operation is order dependent.
        In this implementation, we create an empty module
        and then link it with ``modules[-1]`, ``modules[-2]``,
        ... ``modules[0]``, i.e. the specified modules are
        linked in reverse order.

    Args:
        modules (`iterable`):
            The modules to link. The output
            A list that contains entries of the following kind:

            1. Instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`:
                 ROCm LLVM Python module type.
            2. Instance of `numba.hip.amdgpu.LLVMModuleWrapper`:
                 Numba HIP wrapper for ROCm LLVM Python modules.
            3. ir (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`):
                 Buffer that contains LLVM IR or LLVM BC.
                 Buffer size must be obtainable via `len(...)`.
            4. or a `tuple` that contains:
               * ir (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`):
                   Buffer that contains LLVM IR or LLVM BC.
               * ir_len (`int`):
                   Length of the LLVM IR buffer. Callers can specify numbers smaller than 1
                   or ``None`` to indicate that the buffer length should be derived via ``len(mod)``.
                   Defaults to ``-1``. Not used at all if ``mod`` is an instance of
                   `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        to_bc (`bool`, optional):
            If the result should be LLVM bitcode instead of human-readable LLVM IR.
            Defaults to `True`.
        name (`str`, optional):
            Name for the resulting module.
    Returns:
        `bytes`:
            The result of the linking as LLVM bitcode or human-readable LLVM IR depending on argument ``to_bc``.
    """
    if not len(modules):
        raise ValueError("argument 'modules' must have at least one entry")
    # create LLVM module from every input
    linker_inputs = []
    context = LLVMContextCreate()
    for entry in modules:
        if isinstance(entry, (tuple, list)):
            wrapper = LLVMModuleWrapper(*entry)
        else:
            wrapper = LLVMModuleWrapper(entry)
        linker_inputs.append(wrapper.create_mod_in_context(context))

    # LLVMLinkModules2(Dest, Src) "Links the source module into the destination module. The source module is destroyed."
    dest = LLVMModuleCreateWithNameInContext(name.encode(), context)
    for src in reversed(linker_inputs):
        if LLVMLinkModules2(dest, src) > 0:
            raise RuntimeError("An error has occurred")
    result = _to_bc(dest) if to_bc else _to_ir(dest)
    # clean up
    LLVMDisposeModule(dest)
    LLVMContextDispose(context)
    return result


def set_linkage_for_functions(
    mod, names, linkage=None, mod_len: int = -1, to_bc: bool = True
):
    """Set the linkage of selected defined functions in a module.

    Iterates all functions in ``mod`` and, for each one that is a definition
    (i.e. not just a declaration) *and* whose name is contained in ``names``,
    sets its linkage to ``linkage`` (defaults to ``linkonce_odr``). With
    ``linkonce_odr`` linkage such definitions become discardable at link time
    and coalesce with/yield to an identically named definition from another
    module instead of triggering 'symbol multiply defined'.

    Only the explicitly named symbols are touched. This is intentional: a
    blanket demotion of *every* defined function would also demote definitions
    that the consuming module legitimately needs (e.g. the device-library
    wrapper/getter functions a kernel calls), making them discardable and
    leading to 'undefined symbol' errors at the final link.

    Args:
        mod (UTF-8 `str`, or implementor of the Python buffer protocol such as
            `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
            Either a buffer that contains LLVM IR or LLVM BC or an instance of
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        names (iterable of `str`):
            Exact function (symbol) names whose linkage should be changed. Any
            defined function whose name is not in this collection is left
            untouched.
        linkage (`rocm.bindings.llvm.c.core.LLVMLinkage`, optional):
            The linkage to assign. Defaults to
            `LLVMLinkage.LLVMLinkOnceODRLinkage`.
        mod_len (`int`, optional):
            Length of the buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via
            ``len(mod)``. Defaults to ``-1``. Not used at all if ``mod`` is an
            instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        to_bc (`bool`, optional):
            Return LLVM bitcode (True) or human-readable LLVM IR (False).
            Defaults to True. Ignored if ``mod`` is an
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule` (which is modified
            in place and not serialized).

    Returns:
        `bytes` or `None`:
            The resulting module as LLVM bitcode or human-readable LLVM IR
            (depending on ``to_bc``) if ``mod`` is a buffer. If ``mod`` is an
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule`, it is modified in
            place and `None` is returned.
    """
    if linkage is None:
        linkage = LLVMLinkage.LLVMLinkOnceODRLinkage

    names = set(names)

    def set_linkage_(mod):  # type: (LLVMOpaqueModule) -> None
        if not names:
            return
        for fn, name in iter_functions(mod):
            if LLVMIsDeclaration(fn) == 0 and name in names:
                LLVMSetLinkage(fn, linkage)

    if isinstance(mod, LLVMOpaqueModule):
        set_linkage_(mod)
        return None
    else:
        context = LLVMContextCreate()
        (llvm_mod,) = _get_module_in_context(context, mod, mod_len)
        set_linkage_(llvm_mod)
        result = _to_bc(llvm_mod) if to_bc else _to_ir(llvm_mod)
        # NOTE: module seems to be owned by context; only dispose the context.
        LLVMContextDispose(context)
        return result
