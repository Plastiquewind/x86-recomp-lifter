"""Dead-flag elimination (lift64): flag helpers store only the flags a later instruction can read.

lift_function(dead_flags=True) runs a backward liveness pass over the body and emits flags_<op>_m(c, live, ...), which
cpu64.h defines to store only the EFLAGS bits in `live`. The first part checks the masks the pass picks for small
bodies: a branch keeps what it reads, a jump out of the body or an indirect jump keeps everything, `call` reads
nothing and nothing is live after `ret`. The second lifts small modules of several bodies and checks the masks
module_flag_entries and remask_body narrow across jumps from one body to another. The third compiles the masked helpers with a host Clang (on PATH, or the
CLANG environment variable) and checks, for every helper, width and mask, that the result is the unmasked one, the
flags in the mask are the unmasked ones and the others are left untouched; it is skipped when no Clang is found.

Run: py -3 tools/lift/test_dead_flags64.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lift64_cpu import ALL_FLAGS, FLAG_BITS, Lifter, cpu64_flag_readers, module_flag_entries, remask_body

RUNTIME = os.path.normpath(os.path.join(HERE, "..", "..", "runtime", "recomp64_cpu"))
CF, PF, AF, ZF, SF, OF = (FLAG_BITS[f] for f in ("cf", "pf", "af", "zf", "sf", "of"))
BASE = 0x140001000


def masks(hexcode, dead_flags=True):
    """{instruction address: mask} for each masked helper in the lifted body."""
    lf = Lifter(image_size=0x10000, image_base=0x140000000, dead_flags=dead_flags)
    body = lf.lift_function(bytes.fromhex(hexcode.replace(" ", "")), BASE)
    out = {}
    for line in body.splitlines():
        m = re.search(r"flags_\w+?_m\(c, 0x([0-9A-F]+)u,.*/\* ([0-9A-F]{12}):", line)
        if m:
            out[int(m.group(2), 16)] = int(m.group(1), 16)
    return out, body


CASES = [
    # (what, code, {offset: expected mask})
    ("cmp / je: the branch reads ZF only; the dead sub and add store nothing",
     "4883ec28 4839d1 7404 4883c001 85c0 7502 31c0 4883c428 c3",
     {0x0: 0, 0x4: ZF, 0x9: 0, 0xD: ZF, 0x11: 0, 0x13: 0}),
    ("jb / jl / jp read CF, SF and OF, PF",
     "4839d1 7206 7c04 7a02 90 90 c3",
     {0x0: CF | SF | OF | PF}),
    ("adc reads the CF of the add before it, and its own flags are dead",
     "4801d0 4883d100 c3",
     {0x0: CF, 0x3: 0}),
    ("inc keeps CF, so the CF of the cmp before it reaches the jb after it",
     "4839d1 48ffc0 7202 90 90 c3",
     {0x0: CF, 0x3: CF}),
    ("a jump out of the body keeps every flag",
     "4839d1 e900100000",
     {0x0: ALL_FLAGS}),
    ("falling off the end of the extent keeps every flag",
     "4839d1",
     {0x0: ALL_FLAGS}),
    ("an indirect jump keeps every flag",
     "4839d1 ffe0",
     {0x0: ALL_FLAGS}),
    ("a call reads no flags, and what the caller reads after it is live across it",
     "4839d1 e8f0ffffff 7402 90 90 c3",
     {0x0: ZF}),
    ("a loop: the CF a jb after the loop reads stays live around the back edge, past the dec",
     "4839d1 48ffc9 75fb 7202 90 90 c3",
     {0x0: CF, 0x3: CF | ZF}),
]


def check_masks():
    bad = 0
    for what, code, want in CASES:
        got, body = masks(code)
        exp = {BASE + k: v for k, v in want.items()}
        wrong = {hex(a): (hex(got.get(a, -1)), hex(v)) for a, v in exp.items() if got.get(a) != v}
        if wrong:
            print("FAIL %s: got/want %s\n%s" % (what, wrong, body))
            bad += 1
    # Off by default: every helper stays unmasked.
    got, body = masks(CASES[0][1], dead_flags=False)
    if got or "_m(c," in body:
        print("FAIL Lifter() without dead_flags masks helpers:\n%s" % body)
        bad += 1
    readers = cpu64_flag_readers()
    for name, need in (("flags_adc", CF), ("flags_sbb", CF), ("eflags_pack", ALL_FLAGS), ("op_rcl", CF)):
        if readers.get(name, 0) & need != need:
            print("FAIL cpu64.h reader table: %s reads %#x, want %#x at least" % (name, readers.get(name, 0), need))
            bad += 1
    for name in ("flags_add", "flags_sub", "flags_logicz", "flags_incs", "flags_decs"):
        if readers.get(name):
            print("FAIL cpu64.h reader table: %s does not read flags, table says %#x" % (name, readers[name]))
            bad += 1
    return bad


C_TEST = r"""
#include <stdio.h>
#include "cpu64.h"
uint8_t *recomp_guest_base;
static const uint64_t vals[] = {0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000u,
    0xFFFFFFFFu, 0x0F0F0F0F0F0F0F0Full, 0x7FFFFFFFFFFFFFFFull, 0x8000000000000000ull, 0xFFFFFFFFFFFFFFFFull};
#define N (sizeof vals / sizeof vals[0])
static const unsigned masks[] = {0, RF_CF, RF_PF, RF_AF, RF_ZF, RF_SF, RF_OF, RF_ZF | RF_CF, RF_SF | RF_OF, RF_ALL};
static void fill(CPU *c, uint8_t cf) { c->pf = c->af = c->zf = c->sf = c->of = 9; c->cf = cf; }
/* The flags in `live` as the unmasked helper left them, the others as they were before (`before`). */
static int same(const CPU *full, const CPU *m, const CPU *before, unsigned live) {
    const uint8_t f[6] = {full->cf, full->pf, full->af, full->zf, full->sf, full->of};
    const uint8_t g[6] = {m->cf, m->pf, m->af, m->zf, m->sf, m->of};
    const uint8_t o[6] = {before->cf, before->pf, before->af, before->zf, before->sf, before->of};
    const unsigned bit[6] = {RF_CF, RF_PF, RF_AF, RF_ZF, RF_SF, RF_OF};
    for (int i = 0; i < 6; i++)
        if (g[i] != ((live & bit[i]) ? f[i] : o[i])) return 0;
    return 1;
}
#define BIN(op) \
    for (unsigned ci = 0; ci < 2; ci++) \
    for (int s = 1; s <= 8; s *= 2) for (unsigned i = 0; i < N; i++) for (unsigned j = 0; j < N; j++) \
    for (unsigned k = 0; k < sizeof masks / sizeof masks[0]; k++) { \
        CPU a = {0}, b = {0}, o = {0}; fill(&a, ci); fill(&b, ci); fill(&o, ci); \
        uint64_t r1 = flags_##op(&a, vals[i], vals[j], s), r2 = flags_##op##_m(&b, masks[k], vals[i], vals[j], s); \
        if (r1 != r2 || !same(&a, &b, &o, masks[k])) { \
            printf("FAIL %s sz %d %llx %llx cf %u mask %x\n", #op, s, (unsigned long long)vals[i], \
                   (unsigned long long)vals[j], ci, masks[k]); bad++; } }
#define UN(op) \
    for (unsigned ci = 0; ci < 2; ci++) \
    for (int s = 1; s <= 8; s *= 2) for (unsigned i = 0; i < N; i++) \
    for (unsigned k = 0; k < sizeof masks / sizeof masks[0]; k++) { \
        CPU a = {0}, b = {0}, o = {0}; fill(&a, ci); fill(&b, ci); fill(&o, ci); \
        uint64_t r1 = flags_##op(&a, vals[i], s), r2 = flags_##op##_m(&b, masks[k], vals[i], s); \
        if (r1 != r2 || !same(&a, &b, &o, masks[k])) { \
            printf("FAIL %s sz %d %llx cf %u mask %x\n", #op, s, (unsigned long long)vals[i], ci, masks[k]); bad++; } }
int main(void) {
    int bad = 0;
    BIN(add) BIN(sub) BIN(adc) BIN(sbb)
    UN(logicz) UN(incs) UN(decs)
    printf(bad ? "FAIL\n" : "ok\n");
    return bad != 0;
}
"""


# Modules of several bodies: (what, {offset from BASE: code}, {offset: expected mask after remask_body}). A body's
# code is lifted as its whole extent; the cmp in each is at the body's first byte.
MODULES = [
    ("a jump to a body that writes the flags first: only what the branch itself reads",
     {0x000: "4839d1 0f87f7000000 c3",           # cmp rcx, rdx / ja +0x100 / ret
      0x100: "31c0 c3"},                         # xor eax, eax / ret
     {0x000: CF | ZF}),
    ("a jump to a body that reads SF at its entry keeps SF too",
     {0x000: "4839d1 0f87f7000000 c3",
      0x100: "7801 90 c3"},                      # js +1 / nop / ret
     {0x000: CF | ZF | SF}),
    ("two bodies jumping to each other settle: the jb at B's entry reads CF, A's cmp writes all",
     {0x000: "4839d1 0f87f7000000 c3",
      0x100: "0f82fafeffff 31c0 c3"},            # jb -> A / xor / ret
     {0x000: CF | ZF}),
    ("a jump to an address no body starts at keeps every flag",
     {0x000: "4839d1 0f87f7010000 c3"},          # ja +0x200: nothing there
     {0x000: ALL_FLAGS}),
    ("an extent that ends falls into the body at the next address, which writes the flags first",
     {0x300: "4839d1",
      0x303: "31c0 c3"},
     {0x300: 0}),
    ("... and into one that reads OF there keeps OF",
     {0x300: "4839d1",
      0x303: "7001 90 c3"},                      # jo +1
     {0x300: OF}),
]


def check_modules():
    bad = 0
    for what, bodies, want in MODULES:
        lf = Lifter(image_size=0x10000, image_base=0x140000000, dead_flags=True)
        texts = {BASE + off: lf.lift_function(bytes.fromhex(code.replace(" ", "")), BASE + off)
                 for off, code in bodies.items()}
        entry = module_flag_entries(lf.flag_summaries)
        got = {}
        for va, text in texts.items():
            for line in remask_body(text, lf.flag_summaries[va], entry).splitlines():
                m = re.search(r"flags_\w+?_m\(c, 0x([0-9A-F]+)u,.*/\* ([0-9A-F]{12}):", line)
                if m:
                    got[int(m.group(2), 16)] = int(m.group(1), 16)
        wrong = {hex(BASE + k): (hex(got.get(BASE + k, -1)), hex(v)) for k, v in want.items() if got.get(BASE + k) != v}
        if wrong:
            print("FAIL %s: got/expected %s" % (what, wrong))
            bad += 1
    return bad


def check_helpers():
    clang = os.environ.get("CLANG") or shutil.which("clang")
    if not clang:
        print("skip: no Clang (set CLANG) for the helper check")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = os.path.join(tmp, "t.c"), os.path.join(tmp, "t.exe")
        with open(src, "w") as f:
            f.write(C_TEST)
        subprocess.run([clang, "-O1", "-w", "-I", RUNTIME, src, "-o", exe], check=True)
        r = subprocess.run([exe], capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:])
            return 1
    return 0


def main():
    bad = check_masks() + check_modules() + check_helpers()
    print("FAIL" if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
