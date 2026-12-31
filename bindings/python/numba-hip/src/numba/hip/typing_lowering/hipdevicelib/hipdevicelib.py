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

"""Stubs, signature matching, and implementation support for HIP device library functions.

Stubs, signature matching, and implementation support for HIP device library functions.

Note:
    Parts derived from the following Numba CUDA files:
    `numba/cuda/libdevicedecl.py`, `numba/cuda/libdeviceimpl.py`.
Note:
    Adds overloaded variants such as variants that take
    uint64 and int64 for math functions.
"""

import collections
import enum
import keyword
import logging
import re
import threading

import numba.core.imputils as imputils
import numba.core.typing.templates as typing_templates
import rocm.bindings.clang.cindex as ci
from rocm.version import HIP_VERSION_TUPLE
from llvmlite import ir
from numba.core import cgutils, types

from numba.hip import amdgpu, api_util, hipconfig
from numba.hip.typing_lowering import stubs as numba_hip_stubs

from . import cparser, hipextensions, typemaps
from .hipextensions import DEVICE_FUN_PREFIX, _GET, _RET
from .hipsource import HIPDeviceFunction, HIPSource

_lock = threading.Lock()

_log = logging.getLogger(__name__)


class PtrParmRule(enum.Enum):
    """How a pointer parameter of a device function is exposed to Python."""

    OUT_SCALAR = 0
    """The pointee is a result, appended to the function's return value.

    Correct for the out-pointer families such as ``sincos(double, double*,
    double*)``, which Python sees as ``sincos(x) -> (sin, cos)``.
    """

    ARRAY_INDEX = 1
    """The pointer is an address to read and write, passed as array plus index.

    Correct for ``atomicAdd(int* address, int val)``, which Python sees as
    ``atomic.add(ary, idx, val)`` as in numba CUDA.
    """

    ARRAY_FIRST_ELEMENT = 2
    """As `ARRAY_INDEX`, but the index is implicit and always zero.

    Correct for numba CUDA's ``atomic.compare_and_swap(ary, old, val)``,
    which assigns to the first element of a 1-D array.
    """


# Prescribes, per C function name and parameter position, how a pointer
# parameter is exposed to Python. The first matching pattern wins; a
# parameter the matched entry does not mention stays `OUT_SCALAR`.
#
# Appending an entry and calling
# `numba.hip.typing_lowering.hipdevicelib.reload()` re-creates the stubs.
PTR_PARM_RULES = [
    (
        re.compile(r"^atomicCompareAndSwap$"),
        {0: PtrParmRule.ARRAY_FIRST_ELEMENT},
    ),
    (
        re.compile(r"^(safe|unsafe)?[Aa]tomic\w*$"),
        {0: PtrParmRule.ARRAY_INDEX},
    ),
]

# Stub hierarchy for device functions whose name the splitter cannot
# derive it from. Maps the C function name to the parts of the stub path.
FUNCTION_NAME_PARTS = {
    # The splitter would make this `atomic.compareandswap`.
    "atomicCompareAndSwap": ["atomic", "compare_and_swap"],
}


def ptr_parm_rule(fun_name: str, parm_index: int) -> PtrParmRule:
    """Returns the rule for pointer parameter 'parm_index' of 'fun_name'."""
    global PTR_PARM_RULES
    for pattern, rules in PTR_PARM_RULES:
        if pattern.match(fun_name):
            return rules.get(parm_index, PtrParmRule.OUT_SCALAR)
    return PtrParmRule.OUT_SCALAR


def array_parm_rule(parm_rules: list):
    """Returns the array parameter's rule and what speaks against it.

    Returns:
        tuple: The `PtrParmRule` that exposes a pointer parameter as an
        array, or `None` if there is none, and a reason the signature
        cannot be built, or `None` if it can.
    """
    array_rules = (PtrParmRule.ARRAY_INDEX, PtrParmRule.ARRAY_FIRST_ELEMENT)
    matches = [rule for rule in parm_rules if rule in array_rules]
    if not matches:
        return None, None
    if (
        parm_rules.index(matches[0]) != 0
        or len(matches) > 1
        or PtrParmRule.OUT_SCALAR in parm_rules
    ):
        return None, (
            "only a single leading array parameter without OUT_SCALAR "
            "parameters is supported"
        )
    return matches[0], None


# What became of one overloaded variant of a stub's device function.
# `signature` is the Numba signature it is callable through, `skipped`
# the reason there is none. Exactly one of the two is set.
_DeviceFunRecord = collections.namedtuple(
    "DeviceFunRecord",
    "name displayname result_type mangled_name signature parm_rules skipped",
)


def _record_device_fun(
    stub, device_fun, signature=None, parm_rules=None, skipped=None
):
    """Appends what became of 'device_fun' to the stub's record."""
    stub._device_funs_.append(
        _DeviceFunRecord(
            name=device_fun.name,
            displayname=device_fun.displayname,
            result_type=device_fun.result_type().spelling,
            mangled_name=device_fun.mangled_name,
            signature=signature,
            parm_rules=parm_rules,
            skipped=skipped,
        )
    )


class HIPDeviceLib:
    """Generate Python stubs and bitcode per GPU architecture.

    Implemented as singleton per GPU architecture.

    Note:
        Bitcode is only generated if the respective property
        is queried first. Can take a few seconds (~2 s on EPYC Rome).
    """

    __INSTANCES = {}

    _HIPDEVICELIB_SOURCE: HIPSource = None

    @classmethod
    def reload(cls):
        """Rewrite the input HIP source and clear the BC cache."""
        cls._HIPDEVICELIB_SOURCE = hipextensions.create_source()
        cls.__INSTANCES.clear()

    def __new__(cls, amdgpu_arch: str = None):
        """Creates/returns the singleton per AMD GPU target ID."""
        if amdgpu_arch is not None:
            amdgpu_arch = amdgpu.canonical_amdgpu_target_id(amdgpu_arch)
        with _lock:
            if not cls._HIPDEVICELIB_SOURCE:
                cls._HIPDEVICELIB_SOURCE = hipextensions.create_source()
            if amdgpu_arch not in cls.__INSTANCES:
                cls.__INSTANCES[amdgpu_arch] = object.__new__(cls)
        return cls.__INSTANCES[amdgpu_arch]

    def __init__(self, amdgpu_arch: str = None):
        """Constructor.

        Initialize a HIPDeviceLib instance for the given AMD GPU architecture.

        Args:
            amdgpu_arch (`str`):
                An AMD GPU arch identifier such as `gfx90a` (MI200 series) or `gfx942` (MI300 series).
                Can also have target features appended that are separated via ":",
                e.g. `gfx90a:sramecc+:xnack-`. The bitcode is compiled for this target ID.

        Note:
            Argument ``amdgpu_arch`` can be `None` but in this case no bitcode can be generated.
            Any attempt will result in an error message.
        Note:
            __init__ might be called multiple times due to the way we implement the
            singleton pattern. Hence, we need to check if attributes set in
            the __init__ routine are already present and if that's
            the case we need to return immediately.
        """
        if hasattr(self, "amdgpu_arch"):
            return
        self._amdgpu_arch: str = None
        self._set_amdgpu_arch(amdgpu_arch)
        self._bitcode = None  # lazily

    @property
    def amdgpu_arch(self):
        return self._amdgpu_arch

    def _set_amdgpu_arch(self, arch: str):
        if arch is not None:
            arch = amdgpu.canonical_amdgpu_target_id(arch)
        self._amdgpu_arch = arch

    @staticmethod
    def create_stubs_decls_impls(
        typing_registry: typing_templates.Registry,
        impl_registry: imputils.Registry,
    ):
        """_summary_"""
        p_atomic_op = re.compile(
            r"(safe|unsafe)?[Aa]tomic([A-Z][A-Za-z]+)_?(\w+)?"
        )  # group 1,3 optional

        def function_renamer_splitter_(name: str):
            """Splits atomics and coordinate getters, strips leading "_".

            Examples:

            * Converts ``"atomicAnd"`` to ``["atomic","and_"]``.
            * Converts ``"atomicAdd"`` to ``["atomic","add"]``.
            * Converts ``"atomicCompareAndSwap"`` to
              ``["atomic","compare_and_swap"]`` via `FUNCTION_NAME_PARTS`.
            * Converts ``"safeAtomicAdd"`` to ``["atomic","safe","add"]``.
            * Converts ``"atomicAdd_system"`` to ``["atomic","system","add"]``.
            * Converts ``"unsafeAtomicAdd_system"`` to ``["atomic","system","safe","add"]``.
            * Converts ``"__syncthreads"`` to ``["syncthreads"]``.
            * Converts ``"{_GET}threadIdx_x"`` to ``["get_threadIdx","x"]``.
            * Converts ``"{_GET}warpsize"`` to ``["get_warpsize"]``.
            * Converts ``"{_RET}__float2half_rn"`` to ``["float2half_rn"]``.

            Note:
                We must ensure that the stub hierarchy parents do not
                map to functions themselves for the attribute resolution to work
                (see numba/hip/target.py). Therefore, we split the atomics in the
                way shown in the examples, i.e. the operation ("add", "min", ...)
                is always the innermost stub.

            Returns:
                list: Parts of the name, which describe a nesting hierarchy.
            """
            nonlocal p_atomic_op

            # These differ from the function they overload in their return
            # type alone, so they are a variant of its stub.
            if name.startswith(_RET):
                name = name[len(_RET) :]

            # example: (unsafe)Atomic(Add)_(system)
            name = name.lstrip("_")
            if name in FUNCTION_NAME_PARTS:
                return list(FUNCTION_NAME_PARTS[name])
            if "atomic" in name.lower():
                name = p_atomic_op.sub(repl=r"atomic.\1.\3.\2", string=name)
                name = name.lower()
                return [
                    # No Python expression can address `atomic.and`.
                    # numba CUDA spells these `and_` and `or_`.
                    f"{part}_" if keyword.iskeyword(part) else part
                    for part in name.split(".")
                    if part
                ]  # remove "", some match groups are optional
            elif name == f"{_GET}warpsize":
                return ["get_warpsize"]
            elif name == "lane_id":
                return ["get_lane_id"]

            for kind in (
                "threadIdx",
                "blockIdx",
                "blockDim",
                "gridDim",
                "global_id",
                "gridsize",
            ):
                for dim in "xyz":
                    if name == f"{_GET}{kind}_{dim}":
                        return [f"get_{kind}", dim]
            return [name]

        def process_stub_(stub, parent, device_fun_variants, name_parts):
            """Registers function signatures and call generators for every stub.
            Args:
                stub (object): Subclass of `numba.hip.stubs.Stub`.
                parent (object): Top-most parent type of the stub type.
                device_fun_variants (list):
                   List of device functions that represent overloaded
                   variants of the function represented by the stub.
                name_parts (list): Parts of renamed and splitted name.
            """
            global DEVICE_FUN_PREFIX
            nonlocal typing_registry
            nonlocal impl_registry

            setattr(stub, "_signatures_", [])
            setattr(stub, "_call_generators_", [])
            setattr(stub, "_device_funs_", [])
            array_index_variants = {}
            array_signatures = []
            array_shapes = set()
            n_scalar_variants = 0
            n_scalar_parms = 0
            indexed = True
            for device_fun in device_fun_variants:
                _log.debug(
                    f"attempting to create Numba signature for function '{device_fun.displayname}: {device_fun.result_type().spelling}'"
                )
                (
                    success,
                    result_type_numba,
                    c_result_type_numba,
                    in_parm_types_numba,
                    parm_types_numba,
                    parm_rules,
                ) = HIPDeviceLib.create_signature(device_fun)
                if not success:
                    _log.debug(
                        f"stub '{'.'.join(name_parts)}' failed to create Numba signature for function '{device_fun.displayname}'"
                    )  # TODO warn -> debug
                    _record_device_fun(
                        stub,
                        device_fun,
                        skipped="no Numba signature",
                    )
                    continue
                _log.debug(
                    f"stub '{'.'.join(name_parts)}': created Numba signature for function '{device_fun.displayname}: {device_fun.result_type().spelling}'"
                )  # TODO warn -> debug
                wrapper_name = DEVICE_FUN_PREFIX + device_fun.mangled_name
                array_rule, problem = array_parm_rule(parm_rules)
                if problem:
                    _log.warning(
                        f"stub '{'.'.join(name_parts)}': {problem}, skipping '{device_fun.displayname}'"
                    )
                    _record_device_fun(
                        stub,
                        device_fun,
                        parm_rules=parm_rules,
                        skipped=problem,
                    )
                    continue
                if array_rule is not None:
                    dtype = parm_types_numba[0]
                    indexed = array_rule == PtrParmRule.ARRAY_INDEX
                    if dtype in array_index_variants:
                        # Two C types can map onto one Numba type, as
                        # `unsigned long` and `unsigned long long` both do.
                        _log.debug(
                            f"stub '{'.'.join(name_parts)}': element type '{dtype}' already taken, skipping '{device_fun.displayname}'"
                        )
                        _record_device_fun(
                            stub,
                            device_fun,
                            parm_rules=parm_rules,
                            skipped=f"element type '{dtype}' already taken",
                        )
                        continue
                    array_index_variants[dtype] = (
                        wrapper_name,
                        parm_types_numba,
                        c_result_type_numba,
                    )
                    n_scalar_parms = len(in_parm_types_numba)
                    array_shapes.add((indexed, n_scalar_parms))
                    signature = typing_templates.signature(
                        result_type_numba,
                        # The template below accepts any ndim and
                        # layout; this states the common case.
                        types.Array(dtype, 1, "A"),
                        *([types.intp] if indexed else []),
                        *in_parm_types_numba,
                    )
                    array_signatures.append(signature)
                    stub._signatures_.append(signature)
                    _record_device_fun(
                        stub,
                        device_fun,
                        signature=signature,
                        parm_rules=parm_rules,
                    )
                    continue
                n_scalar_variants += 1
                signature = typing_templates.signature(
                    result_type_numba, *in_parm_types_numba
                )
                stub._signatures_.append(signature)
                _record_device_fun(
                    stub,
                    device_fun,
                    signature=signature,
                    parm_rules=parm_rules,
                )
                # register call generator
                # Whether the wrapper takes pointers decides how it must
                # be called. The result type cannot answer that: a
                # `types.Tuple` of equal types is a `types.UniTuple`,
                # which is no `types.Tuple` subclass, so `sincos` and
                # `modf` went down the no-pointer path, where the
                # generated call dropped the out-pointer arguments
                # altogether and faulted on the device.
                if PtrParmRule.OUT_SCALAR in parm_rules:
                    stub._call_generators_.append(
                        HIPDeviceLib.register_call_generator_for_function_with_ptr_parms(
                            impl_registry=impl_registry,
                            func_name=wrapper_name,
                            key=stub,
                            result_type_numba=result_type_numba,
                            c_result_type_numba=c_result_type_numba,
                            parm_is_out_ptr=[
                                rule == PtrParmRule.OUT_SCALAR
                                for rule in parm_rules
                            ],
                            parm_types_numba=parm_types_numba,
                        )
                    )
                else:
                    stub._call_generators_.append(
                        HIPDeviceLib.register_call_generator_for_function_without_ptr_parms(
                            impl_registry=impl_registry,
                            func_name=wrapper_name,
                            key=stub,
                            result_type_numba=result_type_numba,
                            parm_types_numba=in_parm_types_numba,
                        )
                    )
            if array_index_variants and (
                n_scalar_variants or len(array_shapes) > 1
            ):
                # One template serves all array variants, and it accepts
                # only an array as first argument. Variants that disagree
                # on the array parameter cannot share it.
                _log.warning(
                    f"stub '{'.'.join(name_parts)}': variants disagree on the array parameter, skipping the array variants"
                )
                stub._signatures_ = [
                    sig
                    for sig in stub._signatures_
                    if sig not in array_signatures
                ]
                array_index_variants = {}
                stub._device_funs_ = [
                    (
                        record._replace(
                            signature=None,
                            skipped="variants disagree on the array parameter",
                        )
                        if record.signature in array_signatures
                        else record
                    )
                    for record in stub._device_funs_
                ]
            HIPDeviceLib.register_stub_template_(
                typing_registry=typing_registry,
                impl_registry=impl_registry,
                stub=stub,
                name_parts=name_parts,
                array_variants=array_index_variants,
                n_scalar_parms=n_scalar_parms,
                indexed=indexed,
            )

        stubs = HIPDeviceLib._HIPDEVICELIB_SOURCE.create_stubs(
            stub_base_class=numba_hip_stubs.Stub,
            function_renamer_splitter=function_renamer_splitter_,
            stub_processor=process_stub_,
        )
        return stubs

    @staticmethod
    def register_stub_template_(
        typing_registry: typing_templates.Registry,
        impl_registry: imputils.Registry,
        stub,
        name_parts: list,
        array_variants: dict,
        n_scalar_parms: int,
        indexed: bool,
    ):
        """Registers the typing template of a stub whose signatures are known.

        Args:
            stub (object): Subclass of `numba.hip.stubs.Stub`.
            name_parts (`list`): Parts of the renamed and split name.
            array_variants (`dict`):
                Per Numba element type, the device function variant that
                takes the array's pointer. Empty for every other stub.
            n_scalar_parms (`int`):
                Number of parameters following the array and its index.
            indexed (`bool`):
                Whether an index follows the array parameter.
        """
        if not len(stub._signatures_):
            return
        typename = DEVICE_FUN_PREFIX + "_".join(
            name_parts
        )  # just a unique name TODO check if current is fine
        if not array_variants:
            template = typing_templates.make_concrete_template(
                name=typename, key=stub, signatures=stub._signatures_
            )
            setattr(stub, "_template_", template)
            typing_registry.register(template)
            return
        stub._call_generators_.extend(
            HIPDeviceLib.register_call_generators_for_function_with_array_index_parm(
                impl_registry=impl_registry,
                key=stub,
                variants=array_variants,
                n_scalar_parms=n_scalar_parms,
                indexed=indexed,
            )
        )
        # An array type is open over dtype, ndim and layout, so a
        # concrete template cannot express these calls.
        template = HIPDeviceLib.make_array_index_template(
            name=typename,
            key=stub,
            variants=array_variants,
            n_scalar_parms=n_scalar_parms,
            indexed=indexed,
        )
        setattr(stub, "_template_", template)
        typing_registry.register(template)

    @staticmethod  # TODO externalize to typemaps -> typemapping
    def create_signature(device_fun: HIPDeviceFunction):
        """Creates a `numba.core.types` signature from the device function.

        How a pointer parameter appears in the signature is prescribed by
        `PTR_PARM_RULES`. By default it is treated as an additional return
        value appended to the function's return value, as in Numba CUDA.

        Returns:
            `tuple`:
                A 6-tuple consisting of (1) a boolean indicating if clang could be mapped
                successfully to Numba types, (2) the result type as seen from Python, (3) the
                result type of the C function itself, which is what the device wrapper returns,
                (4) a list of the input parameter types, (5) a list of all parameter types, and
                (6) a list with one entry per parameter that is the parameter's `PtrParmRule`,
                or `None` if the parameter is no pointer. All entries but the first and last
                are expressed via `numba.core.types` types.
        TODO:
            * Distinguish between void* and pointers to basic type.
        """
        parm_is_ptr = [
            cparser.clang_type_kind(parm_type) == ci.TypeKind.POINTER
            for parm_type in device_fun.parm_types(canonical=True)
        ]
        parm_types_numba = []
        for i, parm_type in enumerate(device_fun.parm_types(canonical=True)):
            if parm_is_ptr[i]:
                parm_types_numba.append(
                    typemaps.map_clang_to_numba_core_type(
                        parm_type.get_pointee()
                    )
                )
            else:
                parm_types_numba.append(
                    typemaps.map_clang_to_numba_core_type(parm_type)
                )
        parm_rules = [
            ptr_parm_rule(device_fun.name, i) if is_ptr else None
            for i, is_ptr in enumerate(parm_is_ptr)
        ]
        result_types_numba = [
            parm_type_numba
            for i, parm_type_numba in enumerate(parm_types_numba)
            if parm_rules[i] == PtrParmRule.OUT_SCALAR
        ]
        # An `ARRAY_INDEX` pointee is neither a result nor an input of its
        # own type: Python passes an array and an index instead. It stays in
        # 'parm_types_numba', which is what names the element type.
        in_parm_types_numba = [
            parm_type_numba
            for i, parm_type_numba in enumerate(parm_types_numba)
            if parm_rules[i] is None
        ]
        c_result_type_numba = types.void
        if device_fun.result_type_kind(canonical=True) != ci.TypeKind.VOID:
            c_result_type_numba = typemaps.map_clang_to_numba_core_type(
                device_fun.result_type(canonical=True)
            )
            result_types_numba.insert(0, c_result_type_numba)

        # If a in/out parameter value couldn't be mapped or has
        # been mapped to types.void, we do not generate a signature.
        # Note that typemaps.map_clang_to_numba_core_type returns None
        # if a mapping failed.
        successful_mapping = True
        for numba_type in in_parm_types_numba + result_types_numba:
            if numba_type in (None, types.void):
                successful_mapping = False

        if successful_mapping:
            if len(result_types_numba) > 1:
                result_type_numba = types.Tuple(result_types_numba)
            elif len(result_types_numba):
                result_type_numba = result_types_numba[0]
            else:
                result_type_numba = types.void
        else:
            result_type_numba = None

        return (
            successful_mapping,
            result_type_numba,
            c_result_type_numba,
            in_parm_types_numba,
            parm_types_numba,
            parm_rules,
        )

    @staticmethod
    def make_array_index_template(
        name: str,
        key: object,
        variants: dict,
        n_scalar_parms: int,
        indexed: bool = True,
    ):
        """Creates the typing template for an array-parameter function.

        The call takes an array, an index into it, and the function's
        remaining scalar arguments, mirroring numba CUDA's atomics.

        An array type is open over dtype, ndim and layout, so this cannot
        be a concrete template. Returning an explicit signature is also
        what inserts the argument conversions: the index becomes an
        `intp` and the scalar arguments become the operand types of the
        variant for the array's element type.

        Args:
            name (str): Name of the generated template type.
            key (object): The stub to register the template with.
            variants (dict):
                Maps the element type to the device function variant that
                operates on it.
            n_scalar_parms (int):
                Number of scalar arguments that follow array and index.
            indexed (bool):
                If `False`, the call takes no index and the function
                operates on the first element of a 1-D array, which is
                `PtrParmRule.ARRAY_FIRST_ELEMENT`. Defaults to `True`.

        Returns:
            A subclass of `numba.core.typing.templates.AbstractTemplate`.
        """

        class _ArrayIndexTemplate(typing_templates.AbstractTemplate):
            def generic(self, args, kws):
                if kws or len(args) != int(indexed) + 1 + n_scalar_parms:
                    return None
                aryty = args[0]
                if not isinstance(aryty, types.Array):
                    return None
                if aryty.dtype not in variants:
                    return None
                if not indexed:
                    if aryty.ndim != 1:
                        return None
                    return typing_templates.signature(
                        variants[aryty.dtype][2],
                        aryty,
                        *variants[aryty.dtype][1][1:],
                    )
                idxty = args[1]
                if aryty.ndim == 1 and isinstance(idxty, types.Integer):
                    # Declaring `intp` lets Numba convert the index.
                    idxty = types.intp
                elif isinstance(idxty, types.BaseTuple):
                    if len(idxty) != aryty.ndim or not all(
                        isinstance(ity, types.Integer) for ity in idxty
                    ):
                        return None
                else:
                    return None
                return typing_templates.signature(
                    variants[aryty.dtype][2],
                    aryty,
                    idxty,
                    *variants[aryty.dtype][1][1:],
                )

        _ArrayIndexTemplate.__name__ = name
        _ArrayIndexTemplate.key = key
        return _ArrayIndexTemplate

    @staticmethod
    def register_call_generators_for_function_with_array_index_parm(
        impl_registry: imputils.Registry,
        key: object,
        variants: dict,
        n_scalar_parms: int,
        indexed: bool = True,
    ):
        """Registers the call generator for an array-parameter function.

        Computes the address of the indexed array element and passes it to
        the device wrapper, which takes that address as its first argument.

        One generator serves every element type, so unlike the other
        generators it is registered for open argument types and picks the
        device function variant from the array's element type at codegen
        time.

        Returns:
            `list`:
                Tuples of (1) the call generator and (2) the argument types
                it was registered for.
        """

        def callgen(context, builder, sig, args):
            nonlocal variants
            aryty = sig.args[0]
            wrapper_name, parm_types_numba, c_result_type_numba = variants[
                aryty.dtype
            ]

            if indexed:
                # The pointee is the stored value; the operands may differ.
                _, indices = api_util.normalize_indices(
                    context, builder, sig.args[1], args[1], aryty, aryty.dtype
                )
            else:
                indices = [context.get_constant(types.intp, 0)]
            lary = context.make_array(aryty)(context, builder, args[0])
            ptr = cgutils.get_item_pointer(
                context, builder, aryty, lary, indices, wraparound=True
            )

            fargtys = [
                context.get_value_type(parm_type)
                for parm_type in parm_types_numba
            ]
            fargtys[0] = fargtys[0].as_pointer()
            if ptr.type.addrspace != fargtys[0].addrspace:
                # Shared and local arrays live in their own address space.
                ptr = builder.addrspacecast(ptr, fargtys[0])
            fretty = context.get_value_type(c_result_type_numba)
            fnty = ir.FunctionType(fretty, fargtys)
            fn = cgutils.get_or_insert_function(
                builder.module, fnty, wrapper_name
            )
            scalar_args = args[2:] if indexed else args[1:]
            return builder.call(fn, [ptr] + list(scalar_args))

        if not indexed:
            parm_types_numba = [types.Array, *[types.Any] * n_scalar_parms]
            return [
                (
                    impl_registry.lower(key, *parm_types_numba)(callgen),
                    parm_types_numba,
                )
            ]
        call_generators = []
        for idx_ty in (types.intp, types.UniTuple, types.Tuple):
            parm_types_numba = [
                types.Array,
                idx_ty,
                *[types.Any] * n_scalar_parms,
            ]
            call_generators.append(
                (
                    impl_registry.lower(key, *parm_types_numba)(callgen),
                    parm_types_numba,
                )
            )
        return call_generators

    @staticmethod
    def register_call_generator_for_function_without_ptr_parms(
        impl_registry: imputils.Registry,
        func_name: str,
        key: object,
        result_type_numba,
        parm_types_numba,
    ):
        """Registers a call generator for a function without pointer parameters.

        Associates the generator with the stub object 'key'. The generator emits an
        LLVM call when given 'context' (LLVM context), 'builder' (LLVM IR builder),
        'sig' (signature of the function) and 'args' (the actual arguments),
        inserting a declaration of 'func_name' into the builder's module via
        `numba.core.cgutils` ("codegen utils") if it is not there yet.

        Returns:
            `tuple`: A tuple of size 2 that contains (1) the call generator and (2) the argument types.
        """

        def callgen(context, builder, sig, args):
            nonlocal result_type_numba
            nonlocal parm_types_numba
            lmod = builder.module
            fretty = context.get_value_type(result_type_numba)
            fargtys = [
                context.get_value_type(parm_type)
                for parm_type in parm_types_numba
            ]
            fnty = ir.FunctionType(fretty, fargtys)
            fn = cgutils.get_or_insert_function(lmod, fnty, func_name)
            return builder.call(fn, args)

        # NOTE: 'impl_registry.lower(...)' is expanded: 'HIPDeviceLib.impl_registry.functions.append((core, key, *numba_parm_types))' and returns 'core'
        return (
            impl_registry.lower(key, *parm_types_numba)(callgen),
            parm_types_numba,
        )

    @staticmethod
    def register_call_generator_for_function_with_ptr_parms(
        impl_registry: imputils.Registry,
        func_name: str,
        key: object,
        result_type_numba,
        c_result_type_numba,
        parm_types_numba,
        parm_is_out_ptr,
    ):
        """Registers a call generator for a function with out-pointer parameters.

        Associates the generator with the stub object 'key'. The generator emits an
        LLVM call when given 'context' (LLVM context), 'builder' (LLVM IR builder),
        'sig' (signature of the function) and 'args' (the actual arguments),
        inserting a declaration of 'func_name' into the builder's module via
        `numba.core.cgutils` ("codegen utils") if it is not there yet.

        Every pointer parameter is a `PtrParmRule.OUT_SCALAR` one; `array_parm_rule`
        rejects any other mix before this is reached. The caller does not pass it.
        The generator allocates the pointee, passes its address, and loads it back
        into the returned tuple behind the C function's own result, so that
        ``int foo(double* bar)`` is called as ``result, bar = foo()``.

        `PTR_PARM_RULES` prescribes the intent of each pointer parameter.

        TODO:
            * Distinguish between pointers to records and basic types, chars.

        Returns:
            `tuple`: A tuple of size 2 that contains (1) the call generator and (2) the
            parameter types it is registered for, which are 'parm_types_numba' without
            the out pointers.
        """

        def callgen(context, builder, sig, args):
            nonlocal result_type_numba
            nonlocal c_result_type_numba
            nonlocal parm_types_numba
            nonlocal parm_is_out_ptr
            lmod = builder.module

            fargtys = []
            for i, parm_type in enumerate(parm_types_numba):
                ty = context.get_value_type(parm_type)
                if parm_is_out_ptr[i]:
                    ty = ty.as_pointer()
                fargtys.append(ty)

            # The wrapper returns what the C function returns. The tuple
            # that Python sees is assembled from that plus the pointees.
            fretty = context.get_value_type(c_result_type_numba)

            fnty = ir.FunctionType(fretty, fargtys)
            fn = cgutils.get_or_insert_function(lmod, fnty, func_name)

            # For returned values that are returned through a pointer, we need to
            # allocate variables on the stack and pass a pointer to them.
            actual_args = []
            virtual_args = []
            arg_idx = 0
            for i, parm_type in enumerate(parm_types_numba):
                if parm_is_out_ptr[i]:
                    # Allocate space for return value and add to args
                    tmp_arg = cgutils.alloca_once(
                        builder, context.get_value_type(parm_type)
                    )
                    actual_args.append(tmp_arg)
                    virtual_args.append(tmp_arg)
                else:
                    actual_args.append(args[arg_idx])
                    arg_idx += 1

            ret = builder.call(fn, actual_args)

            # Following the call, we need to assemble the returned values into a
            # tuple for returning back to the caller.
            tuple_args = []
            if c_result_type_numba != types.void:
                tuple_args.append(ret)
            for parm_type in virtual_args:
                tuple_args.append(builder.load(parm_type))

            if not isinstance(result_type_numba, types.BaseTuple):
                return tuple_args[0]
            if isinstance(result_type_numba, types.UniTuple):
                return cgutils.pack_array(builder, tuple_args)
            else:
                return cgutils.pack_struct(builder, tuple_args)

        # Now register the implementation for the signature without pointer
        # parameters, i.e., where the pointer parameters have been transformed
        # to result parameters.
        in_parm_types_numba = [
            parm_type_numba
            for i, parm_type_numba in enumerate(parm_types_numba)
            if not parm_is_out_ptr[i]
        ]
        # NOTE: 'impl_registry.lower(...)' is expanded: 'HIPDeviceLib.impl_registry.functions.append((core, key, *in_parm_types_numba))' and returns 'core'
        return (
            impl_registry.lower(key, *in_parm_types_numba)(callgen),
            in_parm_types_numba,
        )

    @property
    def bitcode(self):
        """Returns the bitcode-version of the HIP device lib"""
        if self.amdgpu_arch is None:
            raise ValueError(
                "cannot generate bitcode for AMDGPU architecture 'None'"
            )
        if self._bitcode is None:
            self._bitcode = self._create_hiprtc_runtime_bitcode()
        return self._bitcode

    def _create_hiprtc_runtime_bitcode(self):
        """Create bitcode from the HIPRTC runtime header.

        The routine performs the following steps:

        1. Per device function (typically with inline attribute) in the HIPRTC runtime header file,
        this routine generates a wrapper functions that calls the original function.
        This "un-inlines" all functions that have inline and forceinline attributes.
        2. Finally both files (1) HIPRTC runtime header and (2) device function wrappers
        are combined and translated to bitcode via an HIP-to-LLVM-BC AMD COMGR compilation action.

        The name of all device wrapper functions is chosen as ``prefix`` + mangled name of the wrapped function.
        The prefix is prepended to prevent conflicts with the types/functions declared/defined by the HIPRTC runtime header.
        """
        global DEVICE_FUN_PREFIX
        wrappers = (
            HIPDeviceLib._HIPDEVICELIB_SOURCE.render_device_function_wrappers(
                prefix=DEVICE_FUN_PREFIX
            )
        )

        hipdevicelib_src = self._HIPDEVICELIB_SOURCE.source + wrappers

        # print(hipdevicelib_source)
        (bcbuf, logbuf, diagnosticbuf) = amdgpu.comgr.compile_hip_source_to_llvm(
            amdgpu_arch=self.amdgpu_arch,
            extra_opts=["-D__HIPCC_RTC__"],
            hip_version_tuple=HIP_VERSION_TUPLE,
            comgr_logging=False,
            source=hipdevicelib_src,
            to_llvm_ir=False,
        )  # TODO logbuf, diagnosticbuf not accessible currently due to error check method in rocm.comgr
        if hipconfig.DEVICE_LIB_LINKONCE_ODR:
            # Demote only the known-culprit, header-defined device functions
            # with external linkage (e.g. cooperative_groups::this_cluster) to
            # 'linkonce_odr' so they do not cause 'symbol multiply defined' when
            # this device library is linked against an external module that
            # carries the same symbol. Restricting this to an allow-list leaves
            # the device library's own wrapper/getter functions at their
            # original linkage so kernels can still resolve them.
            bcbuf = amdgpu.set_linkage_for_functions(
                bcbuf, hipconfig.DEVICE_LIB_LINKONCE_ODR_SYMBOLS
            )
        return bcbuf
