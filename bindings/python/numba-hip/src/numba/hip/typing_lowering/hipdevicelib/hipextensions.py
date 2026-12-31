# MIT License
#
# Modifications Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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

"""The HIP C++ source the device library is parsed and compiled from.

The source is the HIPRTC runtime header plus what this module appends to
it: coordinate getters, device functions HIP does not declare itself,
overloaded variants for further argument types, and whatever the user
registered via `numba.hip.set_hip_extensions`.

Appending HIP C++ here is all it takes to get a device function: the
parser then sees it like any other, so its Numba signature, its stub and
its bitcode come from the machinery in `~.hipdevicelib`.
"""

import re
import textwrap

import rocm.bindings.clang.cindex as ci
from rocm import comgr
from rocm.version import ROCM_VERSION_TUPLE

from .hipsource import HIPDeviceFunction, HIPSource

# User-supplied HIP C++, as set by `numba.hip.set_hip_extensions`.
USER_HIP_EXTENSIONS = ""

# Compiler flags for the above, as set by `numba.hip.set_hip_extensions`.
USER_HIP_CFLAGS = []

DEVICE_FUN_PREFIX = "NUMBA_HIP_"

_GET = f"{DEVICE_FUN_PREFIX}GET_"

# Prefix of the overloads that only differ in their return type, which
# C++ cannot express. `function_renamer_splitter_` strips it, so the
# stub is named like every other one.
_RET = f"{DEVICE_FUN_PREFIX}RET_"

# Atomic operations whose result bit pattern does not depend on the
# signedness of their operands. `Max` and `Min` compare and are absent;
# HIP declares their signed variants itself. `Inc` and `Dec` wrap at an
# unsigned bound, which has no signed reading.
_SIGN_AGNOSTIC_ATOMIC_OPS = ("Add", "Sub", "And", "Or", "Xor", "Exch", "CAS")

# Signed integer types and the unsigned type of the same width, which
# two's complement lets the operations above share.
_ATOMIC_SIGNED_TYPES = (
    ("short", "unsigned short int"),
    ("int", "unsigned int"),
    ("long long", "unsigned long long"),
)

# Device functions over ``__half`` whose overload takes and returns
# ``_Float16``, by the number of half parameters.
_HALF_FUNS = {
    1: (
        "__habs",
        "__hneg",
        "__clamp_01",
        "hceil",
        "hcos",
        "hexp",
        "hexp10",
        "hexp2",
        "hfloor",
        "hlog",
        "hlog10",
        "hlog2",
        "hrcp",
        "hrint",
        "hrsqrt",
        "hsin",
        "hsqrt",
        "htrunc",
    ),
    2: (
        "__hadd",
        "__hadd_rn",
        "__hadd_sat",
        "__hsub",
        "__hsub_rn",
        "__hsub_sat",
        "__hmul",
        "__hmul_rn",
        "__hmul_sat",
        "__hdiv",
        "__hmax",
        "__hmax_nan",
        "__hmin",
        "__hmin_nan",
    ),
    3: ("__hfma", "__hfma_sat"),
}

# The same, returning ``bool``.
_HALF_PREDICATES = {
    1: ("__hisinf", "__hisnan"),
    2: (
        "__heq",
        "__hequ",
        "__hge",
        "__hgeu",
        "__hgt",
        "__hgtu",
        "__hle",
        "__hleu",
        "__hlt",
        "__hltu",
        "__hne",
        "__hneu",
    ),
}

# ``__half2<tag>_<mode>`` returns the type, ``__<tag>2half_<mode>``
# takes it. The second direction differs from the ``__half`` function
# in its return type alone, so it needs `_RET`.
_HALF_INT_TYPES = (
    ("int", "int"),
    ("ll", "long long"),
    ("short", "short"),
    ("uint", "unsigned int"),
    ("ull", "unsigned long long"),
    ("ushort", "unsigned short"),
)

# Rounding modes the conversions come in: down, to nearest, up, zero.
_HALF_ROUNDINGS = ("rd", "rn", "ru", "rz")

# Bit casts between a half and an integer of the same width, as
# ``(from half, to half, integer type)``.
_HALF_BIT_CASTS = (
    ("__half_as_short", "__short_as_half", "short"),
    ("__half_as_ushort", "__ushort_as_half", "unsigned short"),
)

# Warp shuffles and the type of their lane or delta parameter.
_HALF_SHUFFLES = (
    ("__shfl", "int"),
    ("__shfl_up", "unsigned int"),
    ("__shfl_down", "unsigned int"),
    ("__shfl_xor", "int"),
)

# Atomics over a ``__half*``. The pointer rules expose these as an
# array and an index, as for every other atomic.
_HALF_ATOMICS = ("atomicAdd", "unsafeAtomicAdd")

# HIP requires a 64-bit mask and ``static_assert``s on anything
# narrower, so every mask-taking warp primitive takes this type.
_SYNC_MASK = "unsigned long long"

# Element types the ``_sync`` shuffles accept, as (C type, the
# template's ``T``). The template is written over ``__half``;
# ``_Float16`` is what the signature mapping has a Numba type for.
_SYNC_SHUFFLE_TYPES = (
    ("int", "int"),
    ("unsigned int", "unsigned int"),
    ("long", "long"),
    ("unsigned long", "unsigned long"),
    ("long long", "long long"),
    ("unsigned long long", "unsigned long long"),
    ("float", "float"),
    ("double", "double"),
    ("_Float16", "__half"),
)

# The ``_sync`` shuffles and the type of their lane or delta
# parameter, which `__shfl_up_sync` and `__shfl_down_sync` spell
# unsigned.
_SYNC_SHUFFLES = (
    ("__shfl_sync", "int"),
    ("__shfl_up_sync", "unsigned int"),
    ("__shfl_down_sync", "unsigned int"),
    ("__shfl_xor_sync", "int"),
)

# `__match_any` and `__match_all` ``static_assert`` on a 4- or 8-byte
# integral or floating point type, which leaves the half out.
_SYNC_MATCH_TYPES = tuple(
    pair for pair in _SYNC_SHUFFLE_TYPES if pair[0] != "_Float16"
)

# The votes and their return type. Each takes a mask and a predicate.
_SYNC_VOTES = (
    ("__all_sync", "int"),
    ("__any_sync", "int"),
    ("__ballot_sync", "unsigned long long"),
)


def create_source() -> HIPSource:
    """Create HIPSource from HIPRTC runtime header file.

    Create an object that allows to parse the HIP C++ entities
    of the HIPRTC runtime header.

    Per coordinate struct ``threadIdx``, ``blockIdx``, ``blockDim``, and ``gridDim``;
    and per direction ``x``, ``y``, and ``z``; this routine further adds a
    wrapper function that accesses members of the struct. The wrapper
    functions have the name ``{_GET}<struct>_<direction>``.

    TODO:
        * Support functions that take/return char*.
        * Support functions take/return vector types such as uchar4, int3, ...
        * Support function that take/return __half, which is defined as struct.
    """
    filename = "source.hip"

    def cursor_filter_(cursor: ci.Cursor):
        """Filter what cursors to consider when parsing device functions."""
        if cursor.location.file and cursor.location.file.name.endswith(
            filename
        ):
            if cursor.kind == ci.CursorKind.FUNCTION_DECL:
                # print(cursor.displayname)
                for parm_type_kind_layers in HIPDeviceFunction(
                    cursor
                ).parm_type_kind_layers(canonical=True):
                    if parm_type_kind_layers[-1] == ci.TypeKind.RECORD:
                        # TODO activate later on for char1...4, int1...4
                        # TODO activate later on for __half, which is a struct
                        return False
                    if parm_type_kind_layers == [
                        ci.TypeKind.POINTER,
                        ci.TypeKind.CHAR_S,
                    ]:
                        return False  # TODO activate later on for C chars
                if "make_mantissa" in cursor.spelling:
                    return False
                if cursor.spelling.startswith("__ldg"):
                    return False
                if cursor.spelling.startswith(
                    "operator"
                ):  # TODO activate later on
                    return False
                return True
        return False

    hiprtc_runtime_source = HIPSource(
        filename=filename,
        source=(
            comgr.HIPRTC_RUNTIME_HEADER
            + _create_extensions()
            + _create_atomic_extensions()
            + _create_signed_atomic_overloads()
            + _create_half_overloads()
            + _create_warp_sync_overloads()
            + _create_printf_primitives()
            + _create_cooperative_groups_primitives()
            + _create_overloads()
            + USER_HIP_EXTENSIONS
        ),
        filter=cursor_filter_,
        append_cflags=["-D__HIPCC_RTC__"] + USER_HIP_CFLAGS,
    )
    hiprtc_runtime_source.check_for_duplicates(log_errors=True)
    return hiprtc_runtime_source


def _create_atomic_extensions():
    """Create the atomic operations HIP does not declare itself.

    Numba CUDA has `atomic.nanmax`, `atomic.nanmin` and
    `atomic.compare_and_swap`, for which HIP has no device function.
    Expressing them in HIP C++ gives them a device function like any
    other, so they get their signatures, their bitcode and their stub
    from the same machinery.

    Note:
        `nanmax` and `nanmin` treat NaN as a missing value, so that
        ``nanmax(NaN, n) == n`` and ``nanmax(n, NaN) == n``. That is
        what `fmax` and `fmin` do, which leaves the compare-exchange
        loop as the only thing to write. Integers cannot be NaN, so
        there the operation is `atomicMax` and `atomicMin`.
    """
    extensions = ""
    # NOTE for some reason, extern "C" cannot be specified.
    # The clang parser seems to ignore these definitions if you do so.
    for op, pick, pickf in (
        ("NanMax", "fmax", "fmaxf"),
        ("NanMin", "fmin", "fminf"),
    ):
        extensions += textwrap.dedent(
            f"""\
            // atomic{op}
            double __attribute__((device)) atomic{op}(double* address, double val) {{
                unsigned long long* as_ull = (unsigned long long*) address;
                unsigned long long assumed, old = *as_ull;
                do {{
                    assumed = old;
                    double updated = {pick}(__longlong_as_double((long long) assumed), val);
                    old = atomicCAS(as_ull, assumed,
                                    (unsigned long long) __double_as_longlong(updated));
                }} while (assumed != old);
                return __longlong_as_double((long long) old);
            }}
            float __attribute__((device)) atomic{op}(float* address, float val) {{
                unsigned int* as_uint = (unsigned int*) address;
                unsigned int assumed, old = *as_uint;
                do {{
                    assumed = old;
                    float updated = {pickf}(__uint_as_float(assumed), val);
                    old = atomicCAS(as_uint, assumed, __float_as_uint(updated));
                }} while (assumed != old);
                return __uint_as_float(old);
            }}
            """
        )
        for ctype in (
            "int",
            "unsigned int",
            "long long",
            "unsigned long long",
        ):
            extensions += textwrap.dedent(
                f"""\
                {ctype} __attribute__((device)) atomic{op}({ctype}* address, {ctype} val) {{
                    return atomic{op[3:]}(address, val);
                }}
                """
            )
    # Numba CUDA restricts compare_and_swap to integers.
    # HIP declares no signed 64-bit 'atomicCAS', but comparing and
    # exchanging is insensitive to signedness, so the unsigned one
    # does the job on the same bit pattern.
    extensions += "// atomicCompareAndSwap\n"
    for ctype, as_ctype in (
        ("int", "int"),
        ("unsigned int", "unsigned int"),
        ("long long", "unsigned long long"),
        ("unsigned long long", "unsigned long long"),
    ):
        extensions += textwrap.dedent(
            f"""\
            {ctype} __attribute__((device)) atomicCompareAndSwap({ctype}* address, {ctype} compare, {ctype} val) {{
                return ({ctype}) atomicCAS(({as_ctype}*) address,
                                           ({as_ctype}) compare,
                                           ({as_ctype}) val);
            }}
            """
        )
    return extensions


def _declares(
    header: str, name: str, ctype: str, pointer: bool = True
) -> bool:
    """Whether 'header' declares 'name' with 'ctype' as first parameter.

    The parameter list is anchored at the opening parenthesis, so probing
    for ``long long`` does not match ``unsigned long long``. Without
    'pointer' the parameter is taken by value.

    Note:
        This searches the header text, not the parsed declarations. It
        misses a declaration that arrives through an ``#include`` or a
        macro, or that spells the type differently, such as
        ``long long int``. ``TestSignedAtomicOverloads`` in
        ``tests/numba-hip/hippy/test_atomics.py`` checks the result
        against the parsed device functions.
    """
    spaced = ctype.replace(" ", r"\s+")
    tail = r"\s*\*" if pointer else r"\s*\w*\s*[,)]"
    return bool(re.search(rf"\b{name}\s*\(\s*{spaced}{tail}", header))


def _declares_returning(header: str, name: str, ctype: str) -> bool:
    """Whether 'header' declares 'name' as returning 'ctype'."""
    spaced = ctype.replace(" ", r"\s+")
    return bool(re.search(rf"\b{spaced}\s+{name}\s*\(", header))


def _declares_template(header: str, name: str) -> bool:
    """Whether 'header' declares 'name' as a function template."""
    return bool(re.search(rf"template\s*<[^>]*>[^;]*?\b{name}\s*\(", header))


def _create_signed_atomic_overloads():
    """Create the signed atomic variants HIP does not declare itself.

    HIP declares `atomicAdd` for ``unsigned long long`` but not for
    ``long long``, which is numpy's default integer type, and it declares
    `atomicCAS` for ``unsigned short int`` only. For the operations in
    `_SIGN_AGNOSTIC_ATOMIC_OPS`, two's complement makes the result bit
    pattern independent of the operands' signedness, so the signed
    variant is the unsigned one on a reinterpreted address.

    Note:
        Writing these as HIP C++ keeps the signatures coming from the
        parser, as for every other device function. They were once Numba
        signatures synthesized next to the stub, which had to replicate
        what the signature mapping does.
    """
    header = comgr.HIPRTC_RUNTIME_HEADER
    overloads = ""
    for op in _SIGN_AGNOSTIC_ATOMIC_OPS:
        parms = ("compare", "val") if op == "CAS" else ("val",)
        for name in (f"atomic{op}", f"atomic{op}_system"):
            for ctype, as_ctype in _ATOMIC_SIGNED_TYPES:
                if _declares(header, name, ctype):
                    continue
                if not _declares(header, name, as_ctype):
                    continue  # nothing to delegate to
                signature = ", ".join(f"{ctype} {parm}" for parm in parms)
                arguments = ", ".join(f"({as_ctype}) {parm}" for parm in parms)
                overloads += textwrap.dedent(
                    f"""\
                    // {name}({ctype}*)
                    {ctype} __attribute__((device)) {name}({ctype}* address, {signature}) {{
                        return ({ctype}) {name}(({as_ctype}*) address, {arguments});
                    }}
                    """
                )
    return overloads


def _plain(ctype: str):
    """A parameter of 'ctype' that reaches the delegate unchanged."""
    return (ctype, lambda parm: parm)


def _overload(
    result: str,
    name: str,
    parms,
    template_args=(),
    extra_arguments=(),
    wrapped: str = None,
) -> str:
    """One delegating overload of 'name'.

    'parms' pairs a C type with how the argument reaches the delegate.
    'template_args' is spelled out where the delegate is a template: a
    non-template overload of the same name wins overload resolution, so
    an unqualified call would be the overload calling itself.
    'extra_arguments' reach the delegate without appearing in the
    signature. 'wrapped' names the delegate where it differs from the
    overload's own name, which is what `_RET` needs.
    """
    signature = ", ".join(
        f"{ctype} _{i}" for i, (ctype, _) in enumerate(parms)
    )
    arguments = [expr(f"_{i}") for i, (_, expr) in enumerate(parms)]
    specialization = f"<{', '.join(template_args)}>" if template_args else ""
    call = (
        f"{wrapped or name}{specialization}"
        f"({', '.join(arguments + list(extra_arguments))})"
    )
    if result == "_Float16":
        call = f"static_cast<_Float16>({call})"
    return textwrap.dedent(
        f"""\
        {result} __attribute__((device)) {name}({signature}) {{
            return {call};
        }}
        """
    )


def _create_half_overloads():
    """Create the ``_Float16`` variants of the ``__half`` functions.

    ``__half`` is a C++ struct, which the signature mapping cannot
    express, so every function declared over it is rejected. The struct
    is pure packaging around a ``_Float16``, which the mapping does
    handle, so each overload unwraps its arguments, calls the ``__half``
    function and casts the result back.

    Note:
        Delegating rather than reimplementing keeps HIP's semantics,
        down to the NaN branches in `__hmax` and the sign-bit mask in
        `__habs`, and the wrapper is gone after inlining.

        ``__half2`` is left out, having no Numba type, and so are
        `__ldca` and friends, whose pointer parameter is a load rather
        than an output.
    """
    header = comgr.HIPRTC_RUNTIME_HEADER
    half = ("_Float16", lambda parm: f"__half({parm})")
    half_ptr = ("_Float16*", lambda parm: f"(__half*) {parm}")

    def emit(result, name, parms, pointer=False):
        """Emit unless HIP declares the ``_Float16`` variant itself."""
        if _declares(header, name, "_Float16", pointer=pointer):
            return ""
        return _overload(result, name, parms)

    overloads = ""
    for arity, names in _HALF_FUNS.items():
        for name in names:
            overloads += emit("_Float16", name, [half] * arity)
    for arity, names in _HALF_PREDICATES.items():
        for name in names:
            overloads += emit("bool", name, [half] * arity)
    overloads += emit("float", "__half2float", [half])
    for tag, ctype in _HALF_INT_TYPES:
        for mode in _HALF_ROUNDINGS:
            overloads += emit(ctype, f"__half2{tag}_{mode}", [half])
    for from_half, _, ctype in _HALF_BIT_CASTS:
        overloads += emit(ctype, from_half, [half])
    for name, lane_type in _HALF_SHUFFLES:
        overloads += emit(
            "_Float16", name, [half, _plain(lane_type), _plain("int")]
        )
    for name in _HALF_ATOMICS:
        overloads += emit("_Float16", name, [half_ptr, half], pointer=True)
    return overloads + _create_half_return_overloads(header)


def _create_half_return_overloads(header: str):
    """Create the overloads of the conversions that return a ``__half``.

    C++ does not overload on the return type, so a ``_Float16``
    ``__float2half_rd(float)`` would collide with the ``__half`` one.
    These carry the `_RET` prefix instead, which the stub renamer
    strips, so ``__float2half_rd`` is still the stub ``float2half_rd``.
    """

    def emit(name, ctype):
        if _declares_returning(header, name, "_Float16"):
            return ""
        return _overload(
            "_Float16", f"{_RET}{name}", [_plain(ctype)], wrapped=name
        )

    conversions = [("__float2half", "float")]
    conversions += [(f"__{tag}2half", ctype) for tag, ctype in _HALF_INT_TYPES]
    overloads = ""
    for name, ctype in conversions:
        for mode in _HALF_ROUNDINGS:
            overloads += emit(f"{name}_{mode}", ctype)
    # `__float2half` is the round-to-nearest one without the suffix.
    overloads += emit("__float2half", "float")
    for _, to_half, ctype in _HALF_BIT_CASTS:
        overloads += emit(to_half, ctype)
    return overloads


def _create_warp_sync_overloads():
    """Create the concrete overloads of HIP's ``_sync`` warp templates.

    HIP declares `__shfl_sync` and the rest of the mask-taking warp
    primitives as C++ function templates, which the parser skips: it
    matches function declarations, and a template is not one. So
    ``hip.shfl_sync`` had no callable signature and ``hip.all_sync``
    did not exist.

    Each overload delegates to the template, which keeps
    ``__hip_adjust_mask_for_wave32`` -- what makes a 64-bit mask name
    the right lanes on a wave32 part -- and ``__hip_check_mask``.

    Note:
        Both arities are emitted. HIP's shuffles take an explicit
        ``width``; the three-argument form passes ``warpSize``, which
        is the signature Numba CUDA code is written against. On a
        wave64 part that is 64 lanes, not 32, so a kernel that assumed
        32 has to read ``hip.warpsize``.
    """
    header = comgr.HIPRTC_RUNTIME_HEADER
    if not _declares_template(header, "__shfl_sync"):
        return ""  # HIP_DISABLE_WARP_SYNC_BUILTINS, or an older ROCm
    mask = _plain(_SYNC_MASK)
    predicate = _plain("int")

    def value_parm(ctype, as_ctype):
        if ctype == as_ctype:
            return _plain(ctype)
        return (ctype, lambda parm: f"{as_ctype}({parm})")

    overloads = ""
    for name, offset_type in _SYNC_SHUFFLES:
        for ctype, as_ctype in _SYNC_SHUFFLE_TYPES:
            parms = [mask, value_parm(ctype, as_ctype), _plain(offset_type)]
            template_args = (_SYNC_MASK, as_ctype)
            overloads += _overload(
                ctype, name, parms + [_plain("int")], template_args
            )
            overloads += _overload(
                ctype,
                name,
                parms,
                template_args,
                extra_arguments=("warpSize",),
            )
    for name, result in _SYNC_VOTES:
        overloads += _overload(result, name, [mask, predicate], (_SYNC_MASK,))
    for ctype, as_ctype in _SYNC_MATCH_TYPES:
        value = value_parm(ctype, as_ctype)
        template_args = (_SYNC_MASK, as_ctype)
        overloads += _overload(
            "unsigned long long",
            "__match_any_sync",
            [mask, value],
            template_args,
        )
        overloads += _overload(
            "unsigned long long",
            "__match_all_sync",
            [mask, value, _plain("int*")],
            template_args,
        )
    overloads += _overload("void", "__syncwarp", [mask], (_SYNC_MASK,))
    return overloads + _create_eq_sync_overload(header)


def _create_eq_sync_overload(header: str):
    """Create ``__eq_sync``, which HIP does not declare.

    Every lane agreeing means all of them voted true or none did.
    Expressed over `__all_sync` and `__any_sync` so that the wave32
    mask adjustment stays where HIP does it.
    """
    if _declares(header, "__eq_sync", _SYNC_MASK, pointer=False):
        return ""
    return textwrap.dedent(
        f"""\
        int __attribute__((device)) __eq_sync({_SYNC_MASK} mask, int predicate) {{
            return __all_sync<{_SYNC_MASK}>(mask, predicate) ||
                   !__any_sync<{_SYNC_MASK}>(mask, predicate);
        }}
        """
    )


def _create_printf_primitives():
    """Create the wrappers device printing is built from.

    HIP's device printf is a hostcall, not one call taking a buffer the
    way CUDA's `vprintf` is: `__ockl_printf_begin` opens a message, one
    append per piece threads a descriptor through it, and the append
    flagged last is what sends it. A string is appended as bytes rather
    than as a pointer, so nothing on the host dereferences device
    memory.

    A kernel cannot call the OCKL functions by name. COMGR internalises
    them into this device library and ``-O3`` inlines them away, leaving
    no definition for another module to link against. These wrappers are
    compiled alongside them and do have a name.

    Note:
        ``extern "C"`` keeps them out of the stub tree, since the parser
        ignores such definitions, and gives them the unmangled name the
        lowering calls. OCKL declares them nowhere a HIP program can
        see, hence the declarations.
    """
    return textwrap.dedent(
        """\
        extern "C" __attribute__((device)) unsigned long long
        __ockl_printf_begin(unsigned long long);
        extern "C" __attribute__((device)) unsigned long long
        __ockl_printf_append_args(
            unsigned long long, unsigned int,
            unsigned long long, unsigned long long, unsigned long long,
            unsigned long long, unsigned long long, unsigned long long,
            unsigned long long, unsigned int);
        extern "C" __attribute__((device)) unsigned long long
        __ockl_printf_append_string_n(
            unsigned long long, const char *, unsigned long long,
            unsigned int);

        extern "C" __attribute__((device)) unsigned long long
        NUMBA_HIP_PRINTF_BEGIN() {
            return __ockl_printf_begin(0);
        }

        extern "C" __attribute__((device)) unsigned long long
        NUMBA_HIP_PRINTF_APPEND_ARG(
            unsigned long long msg, unsigned long long arg,
            unsigned int is_last) {
            return __ockl_printf_append_args(
                msg, 1, arg, 0, 0, 0, 0, 0, 0, is_last);
        }

        extern "C" __attribute__((device)) unsigned long long
        NUMBA_HIP_PRINTF_APPEND_STRING(
            unsigned long long msg, const char *data, unsigned long long len,
            unsigned int is_last) {
            return __ockl_printf_append_string_n(msg, data, len, is_last);
        }
        """
    )


def _create_cooperative_groups_primitives():
    """Create the wrapper a grid-wide barrier is built from.

    HIP spells the barrier `cooperative_groups::this_grid().sync()`,
    which is a C++ class template the parser skips, and underneath it is
    `__ockl_grid_sync`, which the HIPRTC header stream does not declare.
    So neither spelling reaches the stub tree.

    A kernel cannot call the OCKL function by name either: COMGR
    internalises it into this device library and ``-O3`` inlines it
    away, leaving no definition for another module to link against.
    This wrapper is compiled alongside it and does have a name.

    Note:
        ``convergent`` keeps the optimizer from moving the barrier
        across divergent control flow, which is what the HIP header
        marks it with as well.

        ``extern "C"`` keeps it out of the stub tree, since the parser
        ignores such definitions, and gives the lowering the unmangled
        name it calls.
    """
    return textwrap.dedent(
        """\
        extern "C" __attribute__((device)) __attribute__((convergent))
        void __ockl_grid_sync(void);

        extern "C" __attribute__((device)) __attribute__((convergent))
        void NUMBA_HIP_GRID_SYNC() {
            __ockl_grid_sync();
        }
        """
    )


def _create_overloads():
    """Create overloaded variants for certain functions.

    Note:
        We follow ``numba/cuda/cudamath.py`` here.
        The HIPRTC runtime header file already contains
        double-float-overloaded variants for math functions such as
        ``sin`` and ``cos``. This routine adds further overloaded
        variants that take ``long long`` and ``unsigned long long``
        as argument and return a ``double``.
        Function ``pow(*,*)`` already has all required overloads.

        We used the following snippet for generating the list of math functions:

        ```python
        from numba import hip
        import math
        # binary ops
        sorted([key for key in vars(math).keys()
            if key in vars(hip) and not key.startswith("_")
            and key.startswith("is")
            and len(getattr(hip,key)._signatures_[0].args)==1])
        # unary double ops
        sorted([key for key in vars(math).keys()
            if key in vars(hip) and not key.startswith("_")
            and not key.startswith("is")
            and len(getattr(hip,key)._signatures_[0].args)==1])
        ```
    TODO:
        * Overload math functions to accept integer arguments, see
          `numba/cuda/cudamath.py`. Typically, ``double`` versions accept unsigned and signed ``long long``.
        * Overload certain math functions to accept fp16 type too,
          `numba/cuda/cudamath.py`.
    """
    overloads = ""
    # 1) Integer functions with ll suffix
    # popcll: (uint64,) -> uint32
    # ffsll: (uint64,) -> uint32, (int64,) -> uint32
    # brevll: (uint64,) -> uint64
    # clzll: (int64,) -> int32
    overloads += textwrap.dedent(
        """\
        // popc
        unsigned int __attribute__((device)) __popc(unsigned long long _0) {
            return __popcll(_0);
        }
        // ffs
        unsigned int __attribute__((device)) __ffs(unsigned long long _0) {
            return __ffsll(_0);
        }
        unsigned int __attribute__((device)) __ffs(long long _0) {
            return __ffsll(_0);
        }
        // brev
        unsigned long long __attribute__((device)) __brev(unsigned long long _0) {
            return __brevll(_0);
        }
        // clz
        int __attribute__((device)) __clz(unsigned long long _0) {
            return __clzll(_0);
        }
        """
    )
    # 2) Math functions
    # 2.a) Boolean functions
    for fun in ["isfinite", "isinf", "isnan"]:
        constant = (
            "true" if fun == "isfinite" else "false"
        )  # infinity, NaN, finiteness are float concepts
        overloads += textwrap.dedent(
            f"""\
            // {fun}
            bool __attribute__((device)) {fun}(unsigned long long _0) {{
                return {constant};
            }}
            bool __attribute__((device)) {fun}(long long _0) {{
                return {constant};
            }}
            """
        )
    # 2.b) Unary functions (real)
    # <fun>(double)->double): <fun>(ull)->double), <fun>(ll)->double)
    # fmt: off
    for fun in [
        'acos', 'acosh', 'asin', 'asinh', 'atan', 'atanh', 'ceil', 'cos',
        'cosh', 'erf', 'erfc', 'exp', 'expm1', 'fabs', 'floor', "frexp",
        'lgamma', 'log', 'log10', 'log1p', 'log2', "modf", 'sin', 'sinh',
        'sqrt', 'tan', 'tanh', 'trunc',
        'radians', 'degrees', 'gamma',
    ]:
        # fmt: on
        if fun in ("modf", "frexp"):
            continue  # these are not further overloaded for integers; see numba/cuda/cudamath.py
        overloads += textwrap.dedent(f"""\
            // {fun}
            double __attribute__((device)) {fun}(unsigned long long _0) {{
                return {fun}(static_cast<double>(_0));
            }}
            double __attribute__((device)) {fun}(long long _0) {{
                return {fun}(static_cast<double>(_0));
            }}
            """)
    # 2.c) Binary functions (real)
    # <fun>(double,double) -> double: <fun>(ull,ull) -> double, <fun>(ll,ll) -> double
    for fun in ['atan2', 'copysign', 'fmod', 'hypot', 'remainder']:
        overloads += textwrap.dedent(f"""\
            // {fun}
            double __attribute__((device)) {fun}(unsigned long long _0, unsigned long long _1) {{
                return {fun}(static_cast<double>(_0),static_cast<double>(_1));
            }}
            double __attribute__((device)) {fun}(long long _0, long long _1) {{
                return {fun}(static_cast<double>(_0),static_cast<double>(_1));
            }}
            """)
    # NOTE: function pow(*,*) already has all required overloads.
    fun = "ldexp"
    # TODO(HIP/AMD): ROCm 6.2.x & ROCm 6.3.0 AMD COMGR (not hipcc and not HIPRTC) translates the
    #                calls in the body of the below functions into @llvm.ldexp.f32.f32 and
    #                and @llvm.ldexp.f64.f64 for some reason while only
    #                @llvm.ldexp.f*.i32 variants are defined.
    #                This then causes linker errors.
    #                Workarounds such as replacing the function calls with
    #                __builtin_amdgcn_ldexp* and __ocml_ldexp_f* did not change
    #               anything. Therefore, we check the ROCm version and disable
    #               these overloads for the time being.
    if ROCM_VERSION_TUPLE < (6, 2, 0):
        overloads += textwrap.dedent(f"""\
            // {fun}
            float __attribute__((device)) {fun}(float _0, float _1) {{
                return {fun}(_0,static_cast<int>(_1));
            }}
            double __attribute__((device)) {fun}(double _0, double _1) {{
                return {fun}(_0,static_cast<int>(_1));
            }}
            """)
    return overloads


def _create_extensions():
    """Create extensions such as getters for threadIdx and blockIdx
    that we can easily identify.
    """
    extensions = ""
    # NOTE for some reason, extern "C" cannot be specified.
    # The clang parser seems to ignore these definitions if you do so.
    for kind in ("threadIdx", "blockIdx", "blockDim", "gridDim"):
        for dim in "xyz":
            extensions += textwrap.dedent(
                f"""\
            unsigned __attribute__((device)) {_GET}{kind}_{dim}() {{
                return {kind}.{dim};
            }}
            """
            )
    for dim in "xyz":
        extensions += textwrap.dedent(
            f"""\
        unsigned __attribute__((device)) {_GET}global_id_{dim}() {{
            return threadIdx.{dim} + blockIdx.{dim} * blockDim.{dim};
        }}

        unsigned __attribute__((device)) {_GET}gridsize_{dim}() {{
            return blockDim.{dim}*gridDim.{dim};
        }}
        """
        )
    # NOTE all lower case "warpsize" in "GET_warpsize" is by purpose;
    #      we follow Numba CUDA here.
    extensions += textwrap.dedent(
        f"""
        int __attribute__((device)) {_GET}warpsize() {{
            return warpSize;
        }}
        """
    )
    # radians, degrees, and gamma (unaries)
    extensions += textwrap.dedent(
        """
        // radians
        double __attribute__((device)) radians(double _0) {{
            return _0 * (HIP_PI / 180.0);
        }}
        float __attribute__((device)) radiansf(float _0) {{
            return _0 * (HIP_PI_F / 180.0f);
        }}
        float __attribute__((device)) radians(float _0) {{
            return radiansf(_0);
        }}
        // degrees
        double __attribute__((device)) degrees(double _0) {{
            return _0 * (180.0 / HIP_PI);
        }}
        float __attribute__((device)) degreesf(float _0) {{
            return _0 * (180.0f / HIP_PI_F);
        }}
        float __attribute__((device)) degrees(float _0) {{
            return degreesf(_0);
        }}
        // gamma (Python uses name 'gamma' instead of 'tgamma')
        double __attribute__((device)) gamma(double _0) {{
            return tgamma(_0);
        }}
        float __attribute__((device)) gamma(float _0) {{
            return tgammaf(_0);
        }}
        """
    )
    return extensions


__all__ = [
    "DEVICE_FUN_PREFIX",
    "USER_HIP_CFLAGS",
    "USER_HIP_EXTENSIONS",
    "create_source",
]
