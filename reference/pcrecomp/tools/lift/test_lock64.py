"""LOCK-prefixed read-modify-writes and XCHG with memory lift as atomics (lift64).

Guest threads run in parallel on the 64-bit host, so `lock inc dword [rcx]` (a reference count) or
`xchg [rax], ecx` (a spin lock) written as a plain read and write would lose another thread's update. A locked RMW
becomes a compare-and-swap loop around the ordinary translation, XCHG with memory an atomic exchange; the memory
operand is read and written only through the loop variables.

Run: py -3 tools/lift/test_lock64.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import capstone

from lift64_cpu import Lifter


def emit(encoding):
    lf = Lifter(image_size=0x10000, image_base=0x140000000)
    insn = next(iter(lf.md.disasm(encoding, 0x140001000)))
    return "\n".join(lf.translate(insn, set()))


CASES = [
    # encoding, what, width, the expression the new value is computed with
    (b"\xf0\xff\x01", "lock inc dword [rcx]", 32, "flags_incs(c, _lo, 4)"),
    (b"\xf0\xff\x09", "lock dec dword [rcx]", 32, "flags_decs(c, _lo, 4)"),
    (b"\xf0\x48\x01\x10", "lock add qword [rax], rdx", 64, "flags_add(c, _lo, c->rdx, 8)"),
    (b"\xf0\x83\x08\x01", "lock or dword [rax], 1", 32, "flags_logicz(c, _lo | 0x1u, 4)"),
    (b"\xf0\x80\x20\x7f", "lock and byte [rax], 0x7f", 8, "flags_logicz(c, _lo & 0x7Fu, 1)"),
    (b"\xf0\x66\x83\x30\x01", "lock xor word [rax], 1", 16, "flags_logicz(c, _lo ^ 0x1u, 2)"),
    (b"\xf0\x11\x08", "lock adc dword [rax], ecx", 32, "flags_adc(c, _lo,"),
]


def main():
    bad = 0
    for enc, what, w, expr in CASES:
        c = emit(enc)
        need = ["atomic_ld%d(_la)" % w, "atomic_cas%d(_la, _lo, _ln)" % w, "_ln = (uint%d_t)(" % w, expr,
                "c->cf = _lcf;"]
        missing = [n for n in need if n not in c]
        plain = [f for f in ("wr8(", "wr16(", "wr32(", "wr64(", "rd8(", "rd16(", "rd32(", "rd64(") if f in c]
        if missing or plain:
            print("FAIL %s: missing %s, plain access %s:\n%s" % (what, missing, plain, c))
            bad += 1
    for enc, what, w, reg in ((b"\x87\x08", "xchg [rax], ecx", 32, "SET32(c->rcx, _o)"),
                              (b"\x48\x87\x08", "xchg [rax], rcx", 64, "SET64(c->rcx, _o)"),
                              (b"\x86\x08", "xchg [rax], cl", 8, "_o")):
        c = emit(enc)
        if "atomic_xchg%d(" % w not in c or reg not in c or "wr%d(" % w in c:
            print("FAIL %s:\n%s" % (what, c))
            bad += 1
    c = emit(b"\x48\x87\xc8")                          # xchg rax, rcx: registers only, no atomic
    if "atomic" in c:
        print("FAIL xchg rax, rcx is not a memory exchange:\n%s" % c)
        bad += 1
    c = emit(b"\x01\x08")                              # add [rax], ecx without the prefix stays plain
    if "atomic" in c or "wr32(" not in c:
        print("FAIL add [rax], ecx without LOCK:\n%s" % c)
        bad += 1
    print("test_lock64: %s" % ("FAILED" if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
