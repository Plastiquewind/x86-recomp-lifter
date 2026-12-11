"""sqrtpd/sqrtps lift in the 64-bit lifter.

Run: py -3 tools/lift/test_sqrtpd64.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lift64_cpu import Lifter


def emit(encoding):
    lf = Lifter(image_size=0x10000, image_base=0x140000000)
    insn = next(iter(lf.md.disasm(encoding, 0x140001000)))
    return "\n".join(lf.translate(insn, set()))


def main():
    bad = 0
    c = emit(bytes.fromhex("660f51c1"))  # sqrtpd xmm0, xmm1
    need = ["c->xmm[0].f64[0] = sqrt(_s.f64[0]);", "c->xmm[0].f64[1] = sqrt(_s.f64[1]);", "XMM _s = c->xmm[1];"]
    missing = [n for n in need if n not in c]
    if missing or "TODO" in c:
        print("FAIL sqrtpd xmm0,xmm1: missing %s:\n%s" % (missing, c))
        bad += 1

    c = emit(bytes.fromhex("0f51c1"))  # sqrtps xmm0, xmm1
    need = ["c->xmm[0].f32[0] = sqrtf(_s.f32[0]);", "c->xmm[0].f32[3] = sqrtf(_s.f32[3]);"]
    missing = [n for n in need if n not in c]
    if missing or "TODO" in c:
        print("FAIL sqrtps xmm0,xmm1: missing %s:\n%s" % (missing, c))
        bad += 1

    c = emit(bytes.fromhex("f20f51c1"))  # sqrtsd xmm0, xmm1
    if "sqrt(" not in c or "TODO" in c or "f64[1]" in c:
        print("FAIL sqrtsd xmm0,xmm1:\n%s" % c)
        bad += 1

    c = emit(bytes.fromhex("f30f51c1"))  # sqrtss xmm0, xmm1
    if "sqrtf(" not in c or "TODO" in c or "f32[1]" in c:
        print("FAIL sqrtss xmm0,xmm1:\n%s" % c)
        bad += 1

    print("test_sqrtpd64: %s" % ("FAILED" if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
