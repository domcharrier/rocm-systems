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

"""AMD GPU target information and target machine creation

This module provides a class `~.AMDGPUTargetMachine` for creating
an LLVM target machine for all supported AMD GPU architectures.
The supported AMD GPU architectures are the keys of the `~.ISA_INFOS`
`dict` attribute of this module. More information on the particular
architecture can be obtained via the corresponding `dict` value.
Both, and the ``xnack``/``sramecc`` settings that a target ID may
specify, come from the installed COMGR (see `~.parse_amdgpu_target_id`).

Attributes:
    TRIPLE (`str`):
        The target triple, 'amdgcn-amd-amdhsa'.
    ISA_INFOS (`dict`):
        Per supported AMD ISA ('gfx...'), a data object
        that can be queried for information about hardware features
        such as the total/addressable number of SGPRs/VGPRs or the size
        of the LDS ('shared memory') as well as about metadata such
        as the vendor or the os.
    ABI_DATA_LAYOUT (`str`):
        Type sizes and alignments of the AMD GPU data layout, which are
        shared by all AMD GPUs. Used for lowering.

An `~.AMDGPUTargetMachine` optimizes modules and, via
`~.AMDGPUTargetMachine.emit_to_memory`, generates relocatable objects or
AMD GPU HSA assembly from them.
"""

__author__ = "Advanced Micro Devices, Inc."

import ctypes
import logging
import threading

from rocm import comgr
from rocm.bindings.llvm.c.core import (
    LLVMContextCreate,
    LLVMContextDispose,
    LLVMDisposeMemoryBuffer,
    LLVMDisposeMessage,
    LLVMGetBufferSize,
    LLVMGetBufferStart,
)
from rocm.bindings.llvm.c.error import (
    LLVMDisposeErrorMessage,
    LLVMGetErrorMessage,
)
from rocm.bindings.llvm.c.target import (
    LLVMInitializeAllAsmParsers,
    LLVMInitializeAllAsmPrinters,
    LLVMInitializeAllTargetInfos,
    LLVMInitializeAllTargetMCs,
    LLVMInitializeAllTargets,
)
from rocm.bindings.llvm.c.targetmachine import (
    LLVMCodeGenFileType,
    LLVMCodeGenOptLevel,
    LLVMCodeModel,
    LLVMCopyStringRepOfTargetData,
    LLVMCreateTargetDataLayout,
    LLVMCreateTargetMachine,
    LLVMDisposeTargetMachine,
    LLVMGetTargetFromTriple,
    LLVMRelocMode,
    LLVMTargetMachineEmitToMemoryBuffer,
)
from rocm.bindings.llvm.c.transforms import passbuilder
from rocm.bindings.llvm.c.types import LLVMOpaqueModule

from . import offload
from .io import _get_module_in_context, _to_bc, _to_ir, _verify

_log = logging.getLogger(__name__)

# see: https://llvm.org/docs/AMDGPUUsage.html#address-spaces
ADDRSPACE_GENERIC = 0
ADDRSPACE_GLOBAL = 1
ADDRSPACE_SHARED = 3
ADDRSPACE_CONSTANT = 4
ADDRSPACE_LOCAL = 5

llvm_amdgpu_kernel_visibility = "protected"
llvm_amdgpu_kernel_calling_convention = "amdgpu_kernel"
llvm_amdgpu_device_fun_visibility = "hidden"
llvm_amdgpu_kernel_address_significance = "local_unnamed_addr"
llvm_amdgpu_device_fun_address_significance = (
    llvm_amdgpu_kernel_address_significance
)


class ISAInfo:
    def __init__(self, info: dict):
        self._info = info

    @property
    def addressable_num_sgprs(self):
        return int(self._info["AddressableNumSGPRs"])

    @property
    def addressable_num_vgprs(self):
        return int(self._info["AddressableNumVGPRs"])

    @property
    def total_num_sgprs(self):
        return int(self._info["TotalNumSGPRs"])

    @property
    def total_num_vgprs(self):
        return int(self._info["TotalNumVGPRs"])

    @property
    def sgpr_alloc_granule(self):
        return int(self._info["SGPRAllocGranule"])

    @property
    def vgpr_alloc_granule(self):
        return int(self._info["VGPRAllocGranule"])

    @property
    def architecture(self):
        return self._info["Architecture"]

    @property
    def eus_per_cu(self):
        return int(self._info["EUsPerCU"])

    @property
    def environment(self):
        return self._info["Environment"]

    @property
    def features(self):
        return self._info["Features"]

    @property
    def lds_bank_count(self):
        return int(self._info["LDSBankCount"])

    @property
    def local_memory_size(self):
        return int(self._info["LocalMemorySize"])

    @property
    def max_flat_work_group_size(self):
        return int(self._info["MaxFlatWorkGroupSize"])

    @property
    def max_waves_per_cu(self):
        return int(self._info["MaxWavesPerCU"])

    @property
    def name(self):
        return self._info["Name"]

    @property
    def os(self):
        return self._info["OS"]

    @property
    def processor(self):
        return self._info["Processor"]

    @property
    def trap_handler_enabled(self):
        return int(self._info["TrapHandlerEnabled"]) > 0

    @property
    def vendor(self):
        return self._info["Vendor"]

    @property
    def version(self):
        return self._info["Version"]

    def __str__(self):
        return (
            f"<numba.hip.amdgputargetmachine.ISAInfo at {hex(id(self))}>(\n"
            + f"   {self.name=},\n"
            + f"   {self.architecture=},\n"
            + f"   {self.vendor=},\n"
            + f"   {self.os=},\n"
            + f"   {self.processor=},\n"
            + f"   {self.features=},\n"
            + f"   {self.environment=},\n"
            + f"   {self.max_flat_work_group_size=},\n"
            + f"   {self.max_waves_per_cu=},\n"
            + f"   {self.eus_per_cu=},\n"
            + f"   {self.addressable_num_sgprs=},\n"
            + f"   {self.addressable_num_vgprs=},\n"
            + f"   {self.total_num_sgprs=},\n"
            + f"   {self.total_num_vgprs=},\n"
            + f"   {self.sgpr_alloc_granule=},\n"
            + f"   {self.vgpr_alloc_granule=},\n"
            + f"   {self.local_memory_size=},\n"
            + f"   {self.lds_bank_count=},\n"
            + f"   {self.trap_handler_enabled=},\n"
            + f"   {self.version=}\n)\n"
        ).replace("self.", "")

    __repr__ = __str__


TRIPLE = "amdgcn-amd-amdhsa"
ISA_INFOS: dict = {
    entry["Processor"]: ISAInfo(entry)
    for entry in comgr.get_isa_metadata_all().values()
}


class AMDGPUTargetInitError(Exception):
    pass


_lock = threading.Lock()


_CODEGEN_OPT_LEVELS = {
    0: LLVMCodeGenOptLevel.LLVMCodeGenLevelNone,
    1: LLVMCodeGenOptLevel.LLVMCodeGenLevelLess,
    2: LLVMCodeGenOptLevel.LLVMCodeGenLevelDefault,
    3: LLVMCodeGenOptLevel.LLVMCodeGenLevelAggressive,
}

_FILE_TYPES = {
    "assembly": LLVMCodeGenFileType.LLVMAssemblyFile,
    "object": LLVMCodeGenFileType.LLVMObjectFile,
}


class AMDGPUTargetMachine:
    """Provides access to LLVM AMDGPU target machines for different AMD GPU ISAs.

    A singleton is created per AMD GPU target ID and code generation
    optimization level. Its methods may be called from several threads:
    each target machine serializes the LLVM calls that use it, as
    `numba.hip` also lowers code outside Numba's global compiler lock,
    e.g. for ``inspect_asm``.
    """

    __INSTANCES = {}

    def __new__(cls, target_cpu: str, codegen_opt_level: int = 2):
        """
        Args:
            target_cpu (`str`):
                AMD GPU target ID, e.g. ``gfx90a`` or ``gfx90a:sramecc+:xnack-``.
                The processor becomes the target machine's CPU, and the
                ``sramecc`` and ``xnack`` settings become its target features.
                A target feature that is not specified is left to LLVM's default.
            codegen_opt_level (`int`):
                Optimization level of the code generator, ``0`` to ``3``,
                as clang maps ``-O0`` to ``-O3``. Defaults to ``2``.
        """
        global _lock
        if codegen_opt_level not in _CODEGEN_OPT_LEVELS:
            raise ValueError(
                f"codegen_opt_level must be 0, 1, 2, or 3; is: {codegen_opt_level}"
            )
        target_ident = (
            offload.canonical_amdgpu_target_id(target_cpu),
            codegen_opt_level,
        )
        with _lock:
            if not len(AMDGPUTargetMachine.__INSTANCES):
                _log.debug("[amdgpu] initialize LLVM target machines")
                LLVMInitializeAllTargetInfos()  # all three inits are required
                LLVMInitializeAllTargets()
                LLVMInitializeAllTargetMCs()
                LLVMInitializeAllAsmPrinters()  # required for emitting code
                LLVMInitializeAllAsmParsers()
            if target_ident not in cls.__INSTANCES:
                instance = object.__new__(cls)
                instance.__init_target_machine(target_cpu, codegen_opt_level)
                cls.__INSTANCES[target_ident] = instance
        return cls.__INSTANCES[target_ident]

    @staticmethod
    def _cpu_and_features(target_id: str):
        """Splits a target ID into an LLVM CPU name and target feature string.

        Example:
            ``"gfx90a:xnack-:sramecc+"`` gives ``("gfx90a", "+sramecc,-xnack")``.
        """
        processor, features = offload.parse_amdgpu_target_id(target_id)
        return processor, ",".join(
            f"{'+' if features[name] else '-'}{name}"
            for name in ("sramecc", "xnack")
            if name in features
        )

    def __init_target_machine(
        self, target_cpu: str, codegen_opt_level: int = 2
    ):
        global TRIPLE

        _log.debug(
            f"[amdgpu] create LLVM AMDGPU target machine for target ID '{target_cpu}'"
        )
        cpu, features = AMDGPUTargetMachine._cpu_and_features(target_cpu)
        triple = TRIPLE.encode("utf-8")

        # create target
        (status, self._target, error) = LLVMGetTargetFromTriple(triple)
        if status > 0:
            msg = str(error)
            LLVMDisposeMessage(error)
            raise AMDGPUTargetInitError(msg)

        # create target machine
        self._keep_alive = (
            triple,
            cpu.encode("utf-8"),
            features.encode("utf-8"),
        )
        self._target_machine = LLVMCreateTargetMachine(
            self._target,
            *self._keep_alive,
            _CODEGEN_OPT_LEVELS[codegen_opt_level],
            LLVMRelocMode.LLVMRelocDefault,
            LLVMCodeModel.LLVMCodeModelDefault,
        )
        self._codegen_opt_level = codegen_opt_level
        self._lock = threading.Lock()
        data_layout = LLVMCreateTargetDataLayout(self._target_machine)
        data_layout_cstr = LLVMCopyStringRepOfTargetData(data_layout)
        self._data_layout = data_layout_cstr.decode("utf-8")
        LLVMDisposeMessage(data_layout_cstr)

    @property
    def data_layout(self):
        return self._data_layout

    @property
    def codegen_opt_level(self):
        return self._codegen_opt_level

    def emit_to_memory(self, mod, mod_len: int = -1, file_type="object"):
        """Generates AMD GPU code for LLVM IR, bitcode, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.

        Args:
            mod (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
                Either a buffer that contains LLVM IR or LLVM BC or an instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
            mod_len (`int`, optional):
                Length of the LLVM IR/BC buffer. Must be supplied if it cannot
                be obtained via ``len(mod)``. Not used at all if ``mod`` is an instance of
                `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
            file_type (`str`, optional):
                ``"object"`` for a relocatable ELF object or ``"assembly"``
                for AMD GPU HSA assembly. Defaults to ``"object"``.

        Returns:
            `bytes`: The relocatable object or the assembly.

        Note:
            Code generation runs IR passes that modify an
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule` input.

        Raises:
            `ValueError`: If ``file_type`` is not supported.
            `RuntimeError`: If LLVM fails to generate code.
        """
        if file_type not in _FILE_TYPES:
            raise ValueError(
                f"file_type must be 'object' or 'assembly'; is: {file_type!r}"
            )
        if isinstance(mod, LLVMOpaqueModule):
            return self._emit_to_memory(mod, _FILE_TYPES[file_type])
        context = LLVMContextCreate()
        try:
            (llvm_mod,) = _get_module_in_context(context, mod, mod_len)
            return self._emit_to_memory(llvm_mod, _FILE_TYPES[file_type])
        finally:
            LLVMContextDispose(context)

    def _emit_to_memory(self, mod, file_type):
        error = ctypes.c_char_p()
        buffer = ctypes.c_void_p()
        with self._lock:
            status = LLVMTargetMachineEmitToMemoryBuffer(
                self._target_machine,
                mod,
                file_type,
                ctypes.addressof(error),
                ctypes.addressof(buffer),
            )
        if status:
            msg = (error.value or b"").decode("utf-8", errors="replace")
            if error.value is not None:
                LLVMDisposeMessage(ctypes.cast(error, ctypes.c_void_p).value)
            raise RuntimeError(f"emitting AMD GPU code failed: {msg}")
        try:
            return ctypes.string_at(
                int(LLVMGetBufferStart(buffer.value)),
                LLVMGetBufferSize(buffer.value),
            )
        finally:
            LLVMDisposeMemoryBuffer(buffer.value)

    def optimize_module(
        self,
        mod,
        mod_len: int = -1,
        passes: str = "default<O3>",
        to_bc: bool = False,
        **pass_builder_opts,
    ):
        r"""Optimizes LLVM IR, bitcode, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.

        Args:
            mod (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
                Either a buffer that contains LLVM IR or LLVM BC or an instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
            mod_len (`int`, optional):
                Length of the LLVM IR/BC buffer. Must be supplied if it cannot
                be obtained via ``len(mod)``. Not used at all if ``mod`` is an instance of
                `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
            passes (UTF-8 `str`):
                The format of this string is the same as opt's -passes argument for the new pass
                manager. Individual passes may be specified, separated by commas. Full
                pipelines may also be invoked using ``default<O3>`` and friends. See opt for
                full reference of the ``passes`` format. Defaults to ``default<O3>``.
            \*\*pass_builder_opts (keyword arguments):
                Pairs of boolean values and keys such as ``VerifyEach`` that can be
                mapped directly to a pass builder option `LLVMPassBuilderOptionsSet<key>`.
                Note that the number of available C API tranforms changes frequently
                with LLVM releases. Hence, this approach to passing such options was chosen.
                The ``passes`` argument is more stable and should be preferred.

        Returns:
            The optimized module in the input format. An
            `rocm.bindings.llvm.c.types.LLVMOpaqueModule` input is optimized
            in place and returned.

        Note:
            A pipeline that runs the verifier, ``'verify'`` or any pipeline
            with the ``VerifyEach`` option, ends a broken module in an abort
            that no caller can catch. The module is therefore verified via
            `rocm.bindings.llvm.c.analysis.LLVMVerifyModule` first, which
            reports the same defect as a return value.
        """
        opts = passbuilder.LLVMCreatePassBuilderOptions()
        option_setter_prefix = "LLVMPassBuilderOptionsSet"
        try:
            for k, v in pass_builder_opts.items():
                try:
                    setter = getattr(passbuilder, option_setter_prefix + k)
                except AttributeError:
                    available_opts = ", ".join(
                        [
                            f'{k.replace(option_setter_prefix, "")}'
                            for k in vars(passbuilder).keys()
                            if k.startswith(option_setter_prefix)
                        ]
                    )
                    raise KeyError(
                        f"unknown pass builder option '{k}', use one of: {available_opts}"
                    ) from None
                if not isinstance(v, bool):
                    raise ValueError(
                        "pass builder option values must be of type 'bool'"
                    )
                setter(opts, int(v))

            if isinstance(mod, LLVMOpaqueModule):
                optimized = mod
                context = None
            else:
                context = LLVMContextCreate()
                (optimized,) = _get_module_in_context(context, mod, mod_len)

            try:
                _verify(optimized)

                with self._lock:
                    err = passbuilder.LLVMRunPasses(
                        optimized,
                        passes.encode("utf-8"),
                        self._target_machine,
                        opts,
                    )
                if err:
                    msg = LLVMGetErrorMessage(err)  # consumes the error
                    err_str = msg.decode("utf-8")  # copies the message
                    LLVMDisposeErrorMessage(msg)
                    raise RuntimeError(
                        f"running passes '{passes}' failed: {err_str}"
                    )

                if isinstance(mod, LLVMOpaqueModule):
                    return optimized
                return _to_bc(optimized) if to_bc else _to_ir(optimized)
            finally:
                if context is not None:
                    # LLVMDisposeModule(optimized)  # note: context has ownership
                    LLVMContextDispose(context)
        finally:
            passbuilder.LLVMDisposePassBuilderOptions(opts)

    def verify_module(self, ir, ir_len: int = -1):
        """Returns verified LLVM IR in the input format.

        Calls ``self.optimize_module`` with ``passes='verify'``.

        Args:
            mod (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`, or `rocm.bindings.llvm.c.types.LLVMOpaqueModule`):
                Either a buffer that contains LLVM IR or LLVM BC or an instance of `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
            mod_len (`int`, optional):
                Length of the LLVM IR/BC buffer. Must be supplied if it cannot
                be obtained via ``len(mod)``. Not used at all if ``mod`` is an instance of
                `rocm.bindings.llvm.c.types.LLVMOpaqueModule`.
        See:
            `~.AMDGPUTargetMachine.optimize_module`.
        Returns:
            The optimized module in the input format.
        """
        return self.optimize_module(ir, ir_len, passes="verify")

    def __del__(self):
        LLVMDisposeTargetMachine(self._target_machine)


# Type sizes and alignments shared by all AMD GPUs. Lowering runs before the
# arch is known and uses this; modules get the arch's full layout later.
ABI_DATA_LAYOUT = (
    "e-p:64:64-p1:64:64-p3:32:32-p4:64:64-p5:32:32-i64:64"
    "-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256"
    "-v512:512-v1024:1024-v2048:2048"
)

__all__ = [
    "ADDRSPACE_GENERIC",
    "ADDRSPACE_GLOBAL",
    "ADDRSPACE_SHARED",
    "ADDRSPACE_CONSTANT",
    "ADDRSPACE_LOCAL",
    "llvm_amdgpu_device_fun_address_significance",
    "llvm_amdgpu_device_fun_visibility",
    "llvm_amdgpu_kernel_address_significance",
    "llvm_amdgpu_kernel_calling_convention",
    "llvm_amdgpu_kernel_visibility",
    "ISAInfo",
    "TRIPLE",
    "ISA_INFOS",
    "AMDGPUTargetInitError",
    "AMDGPUTargetMachine",
    "ABI_DATA_LAYOUT",
]
