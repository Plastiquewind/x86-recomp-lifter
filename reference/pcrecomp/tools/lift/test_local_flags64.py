"""Flags in locals (lift64): a body keeps its status flags in a RECOMP64_FLAGS local, copied to the CPU only where
another body may read them.

localize_flags() rewrites a lifted body: c->zf becomes F.zf, a flag helper is handed &F, the flags live at the
entry are read from the CPU there, and each jump into another body first writes back the flags live at that jump.
The first part checks the rewritten text of small modules. The second compiles each module twice, with the flags in
the CPU and in locals, runs both from the same states and compares every register; it needs a Clang (CLANG, or clang
on PATH). CLANG may carry flags, for instance a cross compiler and its --target; with ADB set to an adb command line
the program is pushed to /data/local/tmp and run there instead of on this machine.

Run: py -3 tools/lift/test_local_flags64.py
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lift64_cpu import ALL_FLAGS, FLAG_BITS, Lifter, localize_flags, module_flag_entries, remask_body

RUNTIME = os.path.normpath(os.path.join(HERE, "..", "..", "runtime", "recomp64_cpu"))
CF, PF, AF, ZF, SF, OF = (FLAG_BITS[f] for f in ("cf", "pf", "af", "zf", "sf", "of"))
BASE = 0x140001000

# Bodies, by offset from BASE; the modules the run check links together do not overlap. Registers carry what the flags were where it matters: setz / seto / sbb read the
# flags a body was entered with.
ENTRY_READER = "410f94c0 410f90c1 4819c0 c3"     # setz r8b / seto r9b / sbb rax, rax / ret
MODULES = {
    "jump": {0x000: "4839d1 0f82f7000000 31c0 c3",   # cmp rcx, rdx / jb +0x100 / xor eax, eax / ret
             0x100: ENTRY_READER},
    "fall": {0x400: "4839d1",                        # cmp rcx, rdx, and the extent ends
             0x403: ENTRY_READER},
    "local": {0x800: "4839d1 7404 4883c001 85c0 7502 31c0 c3"},  # cmp / je / add / test / jne / xor / ret
    "pushf": {0x000: "4839d1 9c 58 c3"},              # cmp / pushfq / pop rax / ret
    "indirect": {0x000: "4839d1 ffe0"},               # cmp / jmp rax
}


def lift(module, local=True):
    """{va: body text} of a module, lifted as generate64.py does."""
    lf = Lifter(image_size=0x10000, image_base=0x140000000, dead_flags=True)
    texts = {BASE + off: lf.lift_function(bytes.fromhex(code.replace(" ", "")), BASE + off)
             for off, code in MODULES[module].items()}
    entry = module_flag_entries(lf.flag_summaries)
    out = {}
    for va, text in texts.items():
        s = lf.flag_summaries[va]
        text = remask_body(text, s, entry)
        out[va] = localize_flags(text, s, entry) if local else text
    return out


def stores(text):
    return [int(m, 16) for m in re.findall(r"flags_to_cpu\(c, &F, 0x([0-9A-F]+)u\)", text)]


def loads(text):
    return [int(m, 16) for m in re.findall(r"flags_from_cpu\(&F, c, 0x([0-9A-F]+)u\)", text)]


def check_text():
    bad = 0

    def fail(what, text):
        nonlocal bad
        print("FAIL %s\n%s" % (what, text))
        bad += 1

    jump = lift("jump")
    a, b = jump[BASE], jump[BASE + 0x100]
    if re.search(r"c->(cf|pf|af|zf|sf|of)\b", a + b) or "flags_sub_m(&F" not in a:
        fail("a body names its flags through F and hands &F to the helpers", a)
    if stores(a) != [CF | ZF | OF] or loads(a):
        fail("the jump into a body that reads ZF and OF writes back CF (the jb's), ZF and OF; nothing is read", a)
    if not re.search(r"if \(F\.cf\) \{ \{ flags_to_cpu\(c, &F, 0x[0-9A-F]+u\); dispatch\(c, 0x[0-9A-F]+ull\); "
                     r"return; \} \}", a):
        fail("the write-back is on the jump's own path", a)
    if loads(b) != [CF | ZF | OF] or stores(b):
        fail("a body that reads ZF, OF and CF at its entry reads them from the CPU, and writes nothing at ret", b)
    fall = lift("fall")[BASE + 0x400]
    if stores(fall) != [CF | ZF | OF]:
        fail("falling off the end of the extent writes back what the next body reads", fall)
    local = lift("local")[BASE + 0x800]
    if stores(local) or loads(local) or "RECOMP64_FLAGS F" not in local:
        fail("flags read only inside the body never touch the CPU", local)
    pushf = lift("pushf")
    if pushf[BASE] != lift("pushf", local=False)[BASE]:
        fail("a body that pushes the flags (a helper that takes the whole CPU) keeps them in the CPU", pushf[BASE])
    ind = lift("indirect")[BASE]
    if "default: { flags_to_cpu(c, &F, 0x%Xu); dispatch_jmp(c, _ind); return; }" % ALL_FLAGS not in ind:
        fail("the indirect jump's way out to the dispatcher writes back every flag", ind)
    return bad


HARNESS = r"""
#include <stdio.h>
#include <string.h>
#include "cpu64.h"
uint8_t *recomp_guest_base;
static uint8_t mem[1 << 16];
void recomp_todo(uint64_t a, const char *w) { printf("todo %%llx %%s\n", (unsigned long long)a, w); }
%(decls)s
static int variant;
void dispatch(CPU *c, uint64_t t)
{
    switch (t) {
%(cases)s
    default: printf("dispatch to %%llx\n", (unsigned long long)t);
    }
}
void dispatch_jmp(CPU *c, uint64_t t) { dispatch(c, t); }
static const uint64_t vals[] = {0, 1, 2, 0x7F, 0x80, 0xFFFFFFFFu, 0x7FFFFFFFFFFFFFFFull, 0x8000000000000000ull,
                                0xFFFFFFFFFFFFFFFFull};
#define N (sizeof vals / sizeof vals[0])
int main(void)
{
    static const uint64_t entries[] = {%(entries)s};
    int bad = 0, runs = 0;
    recomp_guest_base = mem;
    for (unsigned e = 0; e < sizeof entries / sizeof entries[0]; e++)
    for (unsigned i = 0; i < N; i++) for (unsigned j = 0; j < N; j++) for (unsigned f = 0; f < 64; f++) {
        CPU s, r[2];
        memset(&s, 0, sizeof s);
        s.rax = vals[(i + j) %% N]; s.rcx = vals[i]; s.rdx = vals[j]; s.rsp = 0x8000;
        s.cf = f & 1; s.pf = f >> 1 & 1; s.af = f >> 2 & 1; s.zf = f >> 3 & 1; s.sf = f >> 4 & 1; s.of = f >> 5 & 1;
        for (variant = 0; variant < 2; variant++) {
            r[variant] = s;
            dispatch(&r[variant], entries[e]);
        }
        runs++;
        const uint64_t *g0 = &r[0].rax, *g1 = &r[1].rax;
        for (int k = 0; k < 16; k++)
            if (g0[k] != g1[k]) {
                printf("FAIL entry %%llx rcx %%llx rdx %%llx flags %%u: register %%d is %%llx in the CPU, %%llx in locals\n",
                       (unsigned long long)entries[e], (unsigned long long)s.rcx, (unsigned long long)s.rdx, f, k,
                       (unsigned long long)g0[k], (unsigned long long)g1[k]);
                if (++bad > 20) return 1;
            }
    }
    printf("%%d runs, %%s\n", runs, bad ? "FAIL" : "ok");
    return bad != 0;
}
"""


def harness():
    decls, cases, entries = [], [], []
    for module in ("jump", "fall", "local"):
        for variant, local in ((0, False), (1, True)):
            for va, text in lift(module, local).items():
                name = "V%d_%012X" % (variant, va)
                decls.append(text.replace("L_%012X(CPU" % va, "%s(CPU" % name, 1))
                cases.append("    case 0x%Xull: if (variant == %d) { %s(c); return; } break;" % (va, variant, name))
        entries.append("0x%Xull" % (BASE + min(MODULES[module])))
    # Several variants share a case label: fold them into one case per address.
    by_va = {}
    for line in cases:
        va = re.search(r"case (0x[0-9A-F]+ull):", line).group(1)
        by_va.setdefault(va, []).append(line.split(":", 1)[1].strip()[:-len(" break;")])
    case_text = "\n".join("    case %s: %s break;" % (va, " ".join(body)) for va, body in by_va.items())
    protos = "\n".join(re.match(r"void \w+\(CPU \*RECOMP64_RESTRICT c\)", d).group(0) + ";" for d in decls)
    return HARNESS % {"decls": protos + "\n" + "\n\n".join(decls), "cases": case_text, "entries": ", ".join(entries)}


def check_run():
    clang = os.environ.get("CLANG") or shutil.which("clang")
    if not clang:
        print("skip: no Clang (set CLANG) for the run check")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = os.path.join(tmp, "t.c"), os.path.join(tmp, "t")
        with open(src, "w") as f:
            f.write(harness())
        subprocess.run(shlex.split(clang, posix=False) + ["-O2", "-std=gnu11", "-w", "-I", RUNTIME, src, "-o", exe],
                       check=True)
        adb = os.environ.get("ADB")
        if adb:
            adb = shlex.split(adb, posix=False)
            subprocess.run(adb + ["push", exe, "/data/local/tmp/test_local_flags64"], check=True, capture_output=True)
            r = subprocess.run(adb + ["shell", "chmod 755 /data/local/tmp/test_local_flags64 && "
                                      "/data/local/tmp/test_local_flags64; echo rc=$?"], capture_output=True, text=True)
            ok = "rc=0" in r.stdout
        else:
            r = subprocess.run([exe], capture_output=True, text=True)
            ok = r.returncode == 0
        print(r.stdout.strip()[-2000:])
        return 0 if ok else 1


def main():
    bad = check_text() + check_run()
    print("FAIL" if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
