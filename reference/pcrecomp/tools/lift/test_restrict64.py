"""Lifted bodies take a restrict CPU, and with the guest base const a guest store forces no reload (lift64, cpu64.h).

The CPU never lives in guest memory, so lift64 emits `void L_<addr>(CPU *RECOMP64_RESTRICT c)`, and a host that sets
recomp_guest_base once builds its lifted sources with -DRECOMP64_CONST_GUEST_BASE. The compiler may then keep c->rsp
in a host register across guest stores and load the base once per body. The first check needs only Python. The
second compiles a lifted body with Clang (on PATH, or the CLANG environment variable, with extra flags such as a
--target in CLANG_FLAGS) and reads the LLVM IR: with the qualifier c->rsp is loaded once and the base once; with
RECOMP64_RESTRICT defined empty, the stores force reloads, so the check is known to see the difference. It is skipped
when no Clang is found.

Run: py -3 tools/lift/test_restrict64.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from lift64_cpu import Lifter

RUNTIME = os.path.normpath(os.path.join(HERE, "..", "..", "runtime", "recomp64_cpu"))

# push rbp; push rbx; mov [rsp+0x18], rcx; mov rax, [rsp+0x18]; pop rbx; pop rbp; ret
CODE = bytes.fromhex("5553" "48894c2418" "488b442418" "5b5d" "c3")


def lift():
    lf = Lifter(image_size=0x10000, image_base=0x140000000)
    return lf.lift_function(CODE, 0x140001000)


def ir(body, extra):
    clang = os.environ.get("CLANG") or shutil.which("clang")
    if not clang:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "body.c")
        out = os.path.join(tmp, "body.ll")
        with open(src, "w") as f:
            f.write('#include "cpu64.h"\n' + body + "\n")
        flags = os.environ.get("CLANG_FLAGS", "").split()
        subprocess.run([clang, "-O2", "-fno-strict-aliasing", "-fwrapv", "-std=gnu11", "-w", "-S", "-emit-llvm",
                        "-DRECOMP64_CONST_GUEST_BASE", "-I", RUNTIME, src, "-o", out] + flags + extra, check=True)
        with open(out) as f:
            return f.read()


def loads(text):
    """Loads of c->rsp and of recomp_guest_base in the lifted body's IR."""
    body = text[text.index("@L_000140001000("):]
    body = body[:body.index("\n}\n")]
    rsp = set(re.findall(r"(%\d+) = getelementptr (?:inbounds )?(?:nuw )?(?:%struct\.CPU, ptr %0, i64 0, i32 4|i8, ptr %0, i64 32)\b",
                         body))
    n_rsp = sum(1 for m in re.finditer(r"= load i64, ptr (%\d+)", body) if m.group(1) in rsp)
    n_base = body.count("load ptr, ptr @recomp_guest_base")
    return n_rsp, n_base


def main():
    bad = 0
    body = lift()
    if "void L_000140001000(CPU *RECOMP64_RESTRICT c)" not in body:
        print("FAIL the body does not take a restrict CPU:\n%s" % body)
        bad += 1
    with_q = ir(body, [])
    if with_q is None:
        print("skip: no Clang (set CLANG) for the IR check")
    else:
        without_q = ir(body, ["-DRECOMP64_RESTRICT="])
        got, base = loads(with_q)
        plain, _ = loads(without_q)
        if "noalias" not in with_q.split("@L_000140001000(")[1].split(")")[0]:
            print("FAIL the CPU parameter is not noalias in the IR")
            bad += 1
        if got != 1 or base != 1:
            print("FAIL with restrict and a const base: %d loads of c->rsp, %d of the base (want 1 and 1)" % (got, base))
            bad += 1
        if plain <= got:
            print("FAIL without restrict the IR also loads c->rsp %d time(s): the check sees no difference" % plain)
            bad += 1
    print("FAIL" if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
