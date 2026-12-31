# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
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

# Hand-written, included at the end of the generated `cytarget.pyx`. The
# `static inline` initializers of `llvm-c/Target.h` are emitted with bodies
# that call `_call_each` on these tables; see `generators_compiler.py`.
#
# The preprocessor expands LLVM's own target lists into tables of symbol
# names when this module is compiled, exactly as it expands them into calls
# in the `static inline` bodies of `llvm-c/Target.h`. Each name is then
# loaded from libLLVM and called.

cdef extern from *:
    """
    #include "llvm/Config/llvm-config.h"

    #define HP_LLVM_STR_(x) #x
    #define HP_LLVM_STR(x) HP_LLVM_STR_(x)

    static const char* hp_llvm_all_target_infos[] = {
    #define LLVM_TARGET(TargetName) "LLVMInitialize" #TargetName "TargetInfo",
    #include "llvm/Config/Targets.def"
    #undef LLVM_TARGET
        NULL};

    static const char* hp_llvm_all_targets[] = {
    #define LLVM_TARGET(TargetName) "LLVMInitialize" #TargetName "Target",
    #include "llvm/Config/Targets.def"
    #undef LLVM_TARGET
        NULL};

    static const char* hp_llvm_all_target_mcs[] = {
    #define LLVM_TARGET(TargetName) "LLVMInitialize" #TargetName "TargetMC",
    #include "llvm/Config/Targets.def"
    #undef LLVM_TARGET
        NULL};

    static const char* hp_llvm_all_asm_printers[] = {
    #define LLVM_ASM_PRINTER(TargetName) "LLVMInitialize" #TargetName "AsmPrinter",
    #include "llvm/Config/AsmPrinters.def"
    #undef LLVM_ASM_PRINTER
        NULL};

    static const char* hp_llvm_all_asm_parsers[] = {
    #define LLVM_ASM_PARSER(TargetName) "LLVMInitialize" #TargetName "AsmParser",
    #include "llvm/Config/AsmParsers.def"
    #undef LLVM_ASM_PARSER
        NULL};

    static const char* hp_llvm_all_disassemblers[] = {
    #define LLVM_DISASSEMBLER(TargetName) "LLVMInitialize" #TargetName "Disassembler",
    #include "llvm/Config/Disassemblers.def"
    #undef LLVM_DISASSEMBLER
        NULL};

    static const char* hp_llvm_native_target[] = {
    #ifdef LLVM_NATIVE_TARGET
        HP_LLVM_STR(LLVM_NATIVE_TARGETINFO),
        HP_LLVM_STR(LLVM_NATIVE_TARGET),
        HP_LLVM_STR(LLVM_NATIVE_TARGETMC),
    #endif
        NULL};

    static const char* hp_llvm_native_asm_parser[] = {
    #ifdef LLVM_NATIVE_ASMPARSER
        HP_LLVM_STR(LLVM_NATIVE_ASMPARSER),
    #endif
        NULL};

    static const char* hp_llvm_native_asm_printer[] = {
    #ifdef LLVM_NATIVE_ASMPRINTER
        HP_LLVM_STR(LLVM_NATIVE_ASMPRINTER),
    #endif
        NULL};

    static const char* hp_llvm_native_disassembler[] = {
    #ifdef LLVM_NATIVE_DISASSEMBLER
        HP_LLVM_STR(LLVM_NATIVE_DISASSEMBLER),
    #endif
        NULL};
    """
    const char** hp_llvm_all_target_infos
    const char** hp_llvm_all_targets
    const char** hp_llvm_all_target_mcs
    const char** hp_llvm_all_asm_printers
    const char** hp_llvm_all_asm_parsers
    const char** hp_llvm_all_disassemblers
    const char** hp_llvm_native_target
    const char** hp_llvm_native_asm_parser
    const char** hp_llvm_native_asm_printer
    const char** hp_llvm_native_disassembler


cdef int _call_each(const char** names) except -1 nogil:
    """Load and call each `void (void)` function in `names`.

    Returns how many there were; a name libLLVM does not export raises.
    """
    cdef int count = 0
    cdef void* funptr
    while names[count] != NULL:
        funptr = NULL
        __init_symbol(&funptr, names[count])
        (<void (*)() noexcept nogil> funptr)()
        count += 1
    return count
