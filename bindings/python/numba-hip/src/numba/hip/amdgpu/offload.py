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

"""AMD GPU target IDs, Clang offload bundles and embedded offload binaries."""

import ctypes
import functools
import logging
import re
import struct

from rocm import comgr
from rocm.bindings.llvm.c.core import (
    LLVMContextCreate,
    LLVMContextDispose,
    LLVMDisposeModule,
    LLVMGetAsString,
    LLVMGetFirstGlobal,
    LLVMGetInitializer,
    LLVMGetNextGlobal,
    LLVMGetSection,
)

from .amdgpu_generic_families import GENERIC_FAMILIES
from .io import _get_module_in_context

_log = logging.getLogger(__name__)


@functools.cache
def _comgr_isas() -> dict:
    """Maps each AMD GPU processor known to COMGR to its target features.

    Generic processors such as ``gfx9-4-generic`` are included. A feature
    maps to ``"any"`` if it can be switched on and off, and is absent if
    the processor does not support it, e.g. ``{"sramecc": "any", "xnack": "any"}``
    for ``gfx90a`` and ``{}`` for ``gfx1100``.
    """
    return {
        entry["Processor"]: dict(entry["Features"])
        for entry in comgr.get_isa_metadata_all().values()
    }


@functools.cache
def _generic_family(processor: str) -> tuple:
    """Returns the processors that the generic ``processor`` covers.

    A generic processor that COMGR knows but `GENERIC_FAMILIES` lacks
    covers no processor.
    """
    if processor not in GENERIC_FAMILIES:
        _log.warning(
            f"generic AMD GPU processor '{processor}' is not in the generic "
            "families of this numba-hip, it covers no processor"
        )
    return GENERIC_FAMILIES.get(processor, ())


def _is_generic(processor: str) -> bool:
    return processor.endswith("-generic")


def is_human_readable_clang_offload_bundle(filecontent: str):
    """Checks if a file is a bundle of (human-readable) LLVM IR.

    Note:
        Human-readable clang offload bundles contain
        strings such as "; __CLANG_OFFLOAD_BUNDLE____START__ <target-id>"
        and "; __CLANG_OFFLOAD_BUNDLE____END__ <target-id>".
    Note:
        Clang offload bundles that contain bitcode
        contain strings such as: `__CLANG_OFFLOAD_BUNDLE__<target-id>`
    """
    try:
        if isinstance(filecontent, bytes):
            filecontent = filecontent.decode("utf-8")
        return "; __CLANG_OFFLOAD_BUNDLE____END__" in filecontent
    # TODO: specialize error type
    except Exception:
        return False


def amdgpu_target_id(amdgpu_arch: str):
    """Returns a target ID for the AMD GPU arch.

    The resulting string can be used as key
    for results of `split_human_readable_clang_offload_bundle`.
    """
    return f"hip-amdgcn-amd-amdhsa--{amdgpu_arch}"


def split_human_readable_clang_offload_bundle(bundle):
    """Splits a human-readable LLVM IR bundle into its parts.

    Example:

        ```llvm
        ; __CLANG_OFFLOAD_BUNDLE____START__ hip-amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-
        ; ...
        ; __CLANG_OFFLOAD_BUNDLE____END__ hip-amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-
        ; __CLANG_OFFLOAD_BUNDLE____START__ host-x86_64-unknown-linux-gnu-
        ; ...
        ; __CLANG_OFFLOAD_BUNDLE____END__ host-x86_64-unknown-linux-gnu-
        ```

        will reproduce a dictionary with the two keys 'hip-amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-'
        and 'host-x86_64-unknown-linux-gnu-'.

    Note:
        Does not check if "; __CLANG_OFFLOAD_BUNDLE____END__ " is followed by the correct label.

    Returns:
        `dict`:
            A `dict` that holds an IR module per detected target ID.
    """
    result = {}
    if isinstance(bundle, bytes):
        bundle = bundle.decode("utf-8")
    elif not isinstance(bundle, str):
        raise TypeError("expected `str` or `bytes`")

    p_begin = "; __CLANG_OFFLOAD_BUNDLE____START__ "
    p_end = "; __CLANG_OFFLOAD_BUNDLE____END__ "

    cursor: int = 0
    while True:
        begin: int = bundle.find(
            p_begin, cursor
        )  # note: returns -1 on failure
        if begin < 0:
            break
        else:
            next_newline: int = bundle.find("\n", begin)
            target_id: str = bundle[
                begin + len(p_begin) : next_newline
            ]  # noqa: E203
            begin = next_newline + 1  # move at begin of next line
            end: int = bundle.find(p_end, begin)  # note: returns -1 on failure
            if end == -1:
                raise RuntimeError(
                    "no matching __CLANG_OFFLOAD_BUNDLE____END__ found"
                )
            else:
                result[target_id] = bundle[
                    begin:end
                ]  # note: exclusive upper bound
                cursor = end
    return result


def parse_amdgpu_target_id(target_id: str):
    """Splits a target ID as ``llvm::AMDGPU::TargetID::parse`` does.

    The known processors, generic ones included, and their target features
    are those of the installed COMGR. A feature can be set to ``+`` or ``-``
    if COMGR reports it as ``any``. ``""`` and ``generic`` are wildcards
    without target features.

    Example:
        ``"gfx90a:sramecc+:xnack-"`` becomes
        ``("gfx90a", {"sramecc": True, "xnack": False})``.

    Raises:
        `ValueError`: For an unknown processor or an unsupported, repeated
            or malformed target feature.
    """
    processor, *modifiers = target_id.split(":")
    if processor in ("", "generic"):
        settings = {}
    elif processor in _comgr_isas():
        settings = _comgr_isas()[processor]
    else:
        raise ValueError(f"invalid AMD GPU target ID '{target_id}'")
    features = {}
    for modifier in modifiers:
        name, sign = modifier[:-1], modifier[-1:]
        if (
            settings.get(name) != "any"
            or sign not in ("+", "-")
            or name in features
        ):
            raise ValueError(f"invalid AMD GPU target ID '{target_id}'")
        features[name] = sign == "+"
    return (processor, features)


def canonical_amdgpu_target_id(target_id: str) -> str:
    """Returns ``target_id`` with features ordered as LLVM prints them.

    Example:
        ``"gfx90a:xnack-:sramecc+"`` becomes ``"gfx90a:sramecc+:xnack-"``.
    """
    processor, features = parse_amdgpu_target_id(target_id)
    return ":".join(
        [processor]
        + [
            f"{name}{'+' if features[name] else '-'}"
            for name in ("sramecc", "xnack")
            if name in features
        ]
    )


def is_compatible_amdgpu_target_id(
    provided: str, requested: str, allow_generic: bool = True
) -> bool:
    """Checks if code for target ID ``provided`` can be used for target ID ``requested``.

    Follows the LLVM rules, see "Target ID" in ``clang/docs/ClangOffloadBundler.md``:

    * The processors must be the same.
    * A target feature with setting *Any* in ``provided`` is compatible with
      any setting in ``requested``. A target feature with setting *On* or *Off*
      in ``provided`` requires the same setting in ``requested``.

    The check is directional: ``gfx90a`` provides for ``gfx90a:xnack-``,
    but ``gfx90a:xnack-`` does not provide for ``gfx90a``.

    Args:
        provided (`str`):
            Target ID of the available code, e.g., of an offload binary entry.
        requested (`str`):
            Target ID that the code is requested for.
        allow_generic (`bool`, optional):
            Additionally let a generic processor such as ``gfx9-4-generic`` provide
            for the processors of its family in `GENERIC_FAMILIES`, and treat an
            empty or ``generic`` processor as wildcard. This models
            ``llvm::AMDGPU::TargetID::providesFor`` that is used for offload
            binaries (new offload driver).
            The Clang offload bundler (old offload driver) does not do this.
            Defaults to ``True``.
    Returns:
        `bool`: If the target IDs are compatible. ``False`` if ``provided`` is
        invalid or unknown to COMGR, so that such an entry of a bundle or
        offload binary is skipped and the other entries stay usable.
    """
    try:
        provided_processor, provided_features = parse_amdgpu_target_id(
            provided
        )
    except ValueError:
        return False
    requested_processor, requested_features = parse_amdgpu_target_id(requested)
    if provided_processor != requested_processor:
        if not allow_generic:
            return False
        if provided_processor not in (
            "",
            "generic",
        ) and requested_processor not in (
            "",
            "generic",
        ):
            if not _is_generic(
                provided_processor
            ) or requested_processor not in _generic_family(
                provided_processor
            ):
                return False
    return all(
        requested_features.get(name) == value
        for name, value in provided_features.items()
    )


def _select_by_amdgpu_target_id(candidates, amdgpu_arch, allow_generic):
    """Selects an entry from ``(target_id, entry)`` pairs, or ``None``.

    Compatible candidates are preferred in this order: equivalent target ID,
    specific processor, generic processor or wildcard. Within a tier the
    first entry wins, as in CLR's ``ExtractFatBinaryUsingCOMGR``.
    """
    requested = parse_amdgpu_target_id(amdgpu_arch)

    def tier(target_id):
        parsed = parse_amdgpu_target_id(target_id)
        if parsed == requested:
            return 0
        if _is_generic(parsed[0]) or parsed[0] in (
            "",
            "generic",
        ):
            return 2
        return 1

    compatible = [
        (target_id, entry)
        for target_id, entry in candidates
        if is_compatible_amdgpu_target_id(
            target_id, amdgpu_arch, allow_generic
        )
    ]
    if not compatible:
        return None
    # min() keeps the first candidate of a tier
    return min(compatible, key=lambda candidate: tier(candidate[0]))[1]


def _no_compatible_target_id_message(what, amdgpu_arch, available):
    return (
        f"no {what} compatible with AMD GPU target ID '{amdgpu_arch}' "
        f"(available: {', '.join(available) or 'none'}). "
        "Code for a target ID that specifies a target feature setting, "
        "e.g. 'gfx90a:xnack-', can only be used if the requested target ID "
        "specifies the same setting. Compile the input for the processor "
        "only, e.g. with '--offload-arch=gfx90a', or for the device's "
        "target ID, e.g. with '--offload-arch=gfx90a:sramecc+:xnack-'"
    )


def select_clang_offload_bundle_entry(parts: dict, amdgpu_arch: str):
    """Selects the HIP device part for ``amdgpu_arch`` from a split Clang offload bundle.

    Follows the compatibility rules of the Clang offload bundler, see
    `is_compatible_amdgpu_target_id` with ``allow_generic=False``.

    Args:
        parts (`dict`):
            Result of `split_human_readable_clang_offload_bundle`, maps
            bundle entry IDs such as ``hip-amdgcn-amd-amdhsa--gfx90a``
            to the respective part.
        amdgpu_arch (`str`):
            AMD GPU target ID such as ``gfx90a`` or ``gfx90a:sramecc+:xnack-``.
    Returns:
        The selected part of the bundle.
    Raises:
        `RuntimeError`: If there is no compatible HIP device part.
    """
    candidates = []
    for bundle_entry_id, part in parts.items():
        match = re.fullmatch(
            r"(?:hip|hipv4)-amdgcn-amd-amdhsa-[^-]*-(.*)", bundle_entry_id
        )
        if match:
            candidates.append((match.group(1), part))
    result = _select_by_amdgpu_target_id(
        candidates, amdgpu_arch, allow_generic=False
    )
    if result is None:
        raise RuntimeError(
            _no_compatible_target_id_message(
                "HIP device part in Clang offload bundle",
                amdgpu_arch,
                [target_id for target_id, _ in candidates],
            )
        )
    return result


OFFLOAD_SECTION_NAME = ".llvm.offloading"
OFFLOAD_BINARY_MAGIC = b"\x10\xff\x10\xad"
OFFLOAD_KIND_HIP = 4

_OFFLOAD_BINARY_HEADER = struct.Struct("<4sIQQQ")
_OFFLOAD_BINARY_ENTRY = struct.Struct("<HHIQQQQ")
_OFFLOAD_BINARY_STRING_ENTRY_V1 = struct.Struct("<QQ")
_OFFLOAD_BINARY_STRING_ENTRY_V2 = struct.Struct("<QQQ")


def has_embedded_offload_objects(buf) -> bool:
    """Checks if an LLVM IR/BC buffer may embed new-offload-driver device objects.

    Note:
        Clang's new offload driver (e.g. ``-fgpu-rdc -S -emit-llvm`` with
        recent AMD clang versions) emits a host module where the device code is
        stored as an offload binary in a global named ``llvm.embedded.object``
        (section ``.llvm.offloading``). The global's name appears verbatim
        in both human-readable LLVM IR and in the string table of LLVM bitcode.
    Note:
        This is a cheap pre-check, use `extract_embedded_offload_image`
        to actually obtain the device code.
    """
    if isinstance(buf, str):
        return "llvm.embedded.object" in buf
    try:
        return b"llvm.embedded.object" in bytes(buf)
    except TypeError:
        return False


def parse_offload_binaries(data: bytes):
    """Parses one or more concatenated LLVM offload binaries.

    The binary format is defined in ``llvm/Object/OffloadBinary.h``:

    ```
    header:  magic (4 bytes: 0x10FF10AD), version (u32), size (u64),
             entries_offset (u64), entries_count (u64; size of the single entry in version 1)
    entry:   image_kind (u16), offload_kind (u16), flags (u32),
             string_offset (u64), num_strings (u64), image_offset (u64), image_size (u64)
    string:  key_offset (u64), value_offset (u64), value_size (u64; since version 2)
    ```

    Keys are NUL-terminated strings. In version 1, values are NUL-terminated too.

    All offsets are relative to the begin of the respective binary.

    Returns:
        `list`:
            A `list` of `dict` objects, one per entry, with the keys ``image_kind``,
            ``offload_kind``, ``flags``, ``strings`` (`dict`), ``triple``, ``arch``,
            and ``image`` (`bytes`).
    """
    data = bytes(data)

    def c_str(offset):
        return data[offset : data.index(b"\0", offset)].decode("utf-8")

    result = []
    begin = 0
    while begin + _OFFLOAD_BINARY_HEADER.size <= len(data):
        (magic, version, size, entries_offset, entries_count) = (
            _OFFLOAD_BINARY_HEADER.unpack_from(data, begin)
        )
        if magic != OFFLOAD_BINARY_MAGIC:
            if not any(data[begin:]):  # trailing zero padding
                break
            raise ValueError(
                f"invalid offload binary magic at offset {begin}: {magic.hex()}"
            )
        if version < 1 or size < _OFFLOAD_BINARY_HEADER.size:
            raise ValueError(
                f"unsupported offload binary (version: {version}, size: {size})"
            )
        if version == 1:
            entries_count = 1
            string_entry = _OFFLOAD_BINARY_STRING_ENTRY_V1
        else:
            string_entry = _OFFLOAD_BINARY_STRING_ENTRY_V2
        for i in range(entries_count):
            (
                image_kind,
                offload_kind,
                flags,
                string_offset,
                num_strings,
                image_offset,
                image_size,
            ) = _OFFLOAD_BINARY_ENTRY.unpack_from(
                data, begin + entries_offset + i * _OFFLOAD_BINARY_ENTRY.size
            )
            strings = {}
            for j in range(num_strings):
                (key_offset, value_offset, *value_size) = (
                    string_entry.unpack_from(
                        data, begin + string_offset + j * string_entry.size
                    )
                )
                value_begin = begin + value_offset
                if value_size:
                    value = data[
                        value_begin : value_begin + value_size[0]
                    ].decode("utf-8")
                else:
                    value = c_str(value_begin)
                strings[c_str(begin + key_offset)] = value
            image_begin = begin + image_offset
            result.append(
                dict(
                    image_kind=image_kind,
                    offload_kind=offload_kind,
                    flags=flags,
                    strings=strings,
                    triple=strings.get("triple", ""),
                    arch=strings.get("arch", ""),
                    image=data[image_begin : image_begin + image_size],
                )
            )
        begin += size
        begin += -begin % 8  # binaries are 8-byte aligned in the section
    return result


def _is_amdgpu_hsa_triple(triple: str) -> bool:
    """Checks if ``triple`` targets AMD GPUs on HSA.

    LLVM 24 (ROCm 10.2) puts the processor into the arch component,
    e.g. ``amdgpu9.0a-amd-amdhsa``; older LLVM uses ``amdgcn-amd-amdhsa``.
    """
    arch, _, rest = triple.partition("-")
    return (arch == "amdgcn" or arch.startswith("amdgpu")) and (
        rest == "amd-amdhsa" or rest.startswith("amd-amdhsa-")
    )


def _iter_embedded_offload_objects(mod):
    """Yields the raw contents of all globals in the ``.llvm.offloading`` section."""
    glob = LLVMGetFirstGlobal(mod)
    while glob:
        section = LLVMGetSection(glob)
        if (
            section
            and not section.is_ptr_null
            and section.decode() == OFFLOAD_SECTION_NAME
        ):
            length = ctypes.c_size_t(0)
            cstr = LLVMGetAsString(
                LLVMGetInitializer(glob), ctypes.addressof(length)
            )
            yield ctypes.string_at(cstr.as_c_void_p(), length.value)
        glob = LLVMGetNextGlobal(glob)


def extract_embedded_offload_image(buf, buf_len: int, amdgpu_arch: str):
    """Extracts the AMD GPU device module for ``amdgpu_arch`` from a host module.

    See `has_embedded_offload_objects` for a description of the input format.

    Args:
        buf (UTF-8 `str`, or implementor of the Python buffer protocol such as `bytes`):
            Buffer that contains the host module as LLVM IR or LLVM BC.
        buf_len (`int`):
            Length of the buffer. Callers can specify numbers smaller than 1
            or ``None`` to indicate that the buffer length should be derived via ``len(buf)``.
        amdgpu_arch (`str`):
            AMD GPU target ID such as ``gfx90a`` or ``gfx90a:sramecc+:xnack-``.
            An image with an equivalent target ID is preferred, then a specific
            compatible one, then a generic one, see `_select_by_amdgpu_target_id`.
    Returns:
        `bytes`:
            The device module as LLVM IR or LLVM BC.
    Raises:
        `RuntimeError`: If there is no compatible LLVM IR/BC image.
    """
    context = LLVMContextCreate()
    mod = _get_module_in_context(context, buf, buf_len)[0]
    try:
        entries = [
            entry
            for obj in _iter_embedded_offload_objects(mod)
            for entry in parse_offload_binaries(obj)
            if entry["offload_kind"] == OFFLOAD_KIND_HIP
            and _is_amdgpu_hsa_triple(entry["triple"])
        ]
    finally:
        LLVMDisposeModule(mod)
        LLVMContextDispose(context)

    match = _select_by_amdgpu_target_id(
        [(e["arch"], e) for e in entries], amdgpu_arch, allow_generic=True
    )
    if match is None:
        raise RuntimeError(
            _no_compatible_target_id_message(
                "embedded HIP device image",
                amdgpu_arch,
                [e["arch"] for e in entries],
            )
        )
    if match["image"].startswith(b"\x7fELF"):
        raise RuntimeError(
            f"embedded HIP device image for '{match['arch']}' is a code object, "
            "not LLVM IR/BC; compile the input with '-fgpu-rdc'"
        )
    return match["image"]
