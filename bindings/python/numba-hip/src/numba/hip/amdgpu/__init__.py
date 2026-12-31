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

"""AMD GPU compilation with the ROCm LLVM compiler backend

This package wraps the ROCm LLVM compiler backend (the AMDGPU
target, ``amdgcn-amd-amdhsa``) to compile LLVM IR for AMD GPUs.
It parses, converts, verifies, links and cleans up LLVM modules,
and its target machine optimizes them for a given AMD GPU target ID.

The public functions and classes of all submodules (`io`, `link`,
`cleanup`, `offload`, `targetmachine`) and the target machine
constants (`ISA_INFOS`, `TRIPLE`, `ABI_DATA_LAYOUT`, ``ADDRSPACE_*``,
``llvm_amdgpu_*``) are available as ``numba.hip.amdgpu.X``. Other
constants stay in `offload`, and the generated generic families in
`amdgpu_generic_families`. The AMD COMGR utilities are available as
`numba.hip.amdgpu.comgr`.

`~.backend` returns the code generation backend that
`numba.hip.hipconfig.CODEGEN_BACKEND` selects: `numba.hip.amdgpu.comgr`
or `numba.hip.amdgpu.codegen`, which generates code with an LLVM AMDGPU
target machine. Both offer ``compile_bc``, ``compile_bc_to_hsa``,
``compile_hsa``, and the ``has_compile_*`` flags.
"""

from numba.hip import hipconfig

from . import codegen, comgr
from .cleanup import clean_up_kernel_module, iter_functions
from .io import (
    LLVMModuleWrapper,
    llvm_check,
    to_bc,
    to_bc_fast,
    to_bc_from_ir,
    to_ir,
    to_ir_fast,
    to_ir_from_bc,
    verify,
)
from .link import link_modules, set_linkage_for_functions
from .offload import (
    amdgpu_target_id,
    canonical_amdgpu_target_id,
    extract_embedded_offload_image,
    has_embedded_offload_objects,
    is_compatible_amdgpu_target_id,
    is_human_readable_clang_offload_bundle,
    parse_amdgpu_target_id,
    parse_offload_binaries,
    select_clang_offload_bundle_entry,
    split_human_readable_clang_offload_bundle,
)
from .targetmachine import (
    ABI_DATA_LAYOUT,
    ADDRSPACE_CONSTANT,
    ADDRSPACE_GENERIC,
    ADDRSPACE_GLOBAL,
    ADDRSPACE_LOCAL,
    ADDRSPACE_SHARED,
    ISA_INFOS,
    TRIPLE,
    AMDGPUTargetInitError,
    AMDGPUTargetMachine,
    ISAInfo,
    llvm_amdgpu_device_fun_address_significance,
    llvm_amdgpu_device_fun_visibility,
    llvm_amdgpu_kernel_address_significance,
    llvm_amdgpu_kernel_calling_convention,
    llvm_amdgpu_kernel_visibility,
)


def backend():
    """Returns the code generation backend that ``CODEGEN_BACKEND`` selects.

    Reads `numba.hip.hipconfig.CODEGEN_BACKEND` at call time.

    Returns:
        `module`:
            `numba.hip.amdgpu.comgr` for ``"comgr"``, or
            `numba.hip.amdgpu.codegen` for ``"llvm"``.

    Raises:
        `ValueError`: If ``CODEGEN_BACKEND`` was set to another value
            at runtime.
    """
    if hipconfig.CODEGEN_BACKEND == "comgr":
        return comgr
    if hipconfig.CODEGEN_BACKEND == "llvm":
        return codegen
    raise ValueError(
        "hipconfig.CODEGEN_BACKEND must be one of "
        f"{', '.join(hipconfig.CODEGEN_BACKENDS)}; "
        f"is: {hipconfig.CODEGEN_BACKEND!r}"
    )


__all__ = [
    "ABI_DATA_LAYOUT",
    "ADDRSPACE_CONSTANT",
    "ADDRSPACE_GENERIC",
    "ADDRSPACE_GLOBAL",
    "ADDRSPACE_LOCAL",
    "ADDRSPACE_SHARED",
    "AMDGPUTargetInitError",
    "AMDGPUTargetMachine",
    "ISAInfo",
    "ISA_INFOS",
    "LLVMModuleWrapper",
    "TRIPLE",
    "amdgpu_target_id",
    "backend",
    "canonical_amdgpu_target_id",
    "clean_up_kernel_module",
    "extract_embedded_offload_image",
    "has_embedded_offload_objects",
    "is_compatible_amdgpu_target_id",
    "comgr",
    "is_human_readable_clang_offload_bundle",
    "iter_functions",
    "link_modules",
    "llvm_amdgpu_device_fun_address_significance",
    "llvm_amdgpu_device_fun_visibility",
    "llvm_amdgpu_kernel_address_significance",
    "llvm_amdgpu_kernel_calling_convention",
    "llvm_amdgpu_kernel_visibility",
    "llvm_check",
    "parse_amdgpu_target_id",
    "parse_offload_binaries",
    "select_clang_offload_bundle_entry",
    "set_linkage_for_functions",
    "split_human_readable_clang_offload_bundle",
    "to_bc",
    "to_bc_fast",
    "to_bc_from_ir",
    "to_ir",
    "to_ir_fast",
    "to_ir_from_bc",
    "verify",
]
