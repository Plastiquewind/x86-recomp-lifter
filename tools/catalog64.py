"""Build a function catalogue for an x86-64 PE32+ image.

`generate64.py` lifts whatever this file lists and refuses to discover
functions itself: an x64 PE carries .pdata, but that table is neither a
superset nor a subset of the real function set (it splits functions and omits
stack-less leaves). So the catalogue has to be made here, from several
independent kinds of evidence:

  * .pdata            - authoritative start AND end for every framed function
  * exports           - starts nothing inside the image has to call
  * the entry point   - the one function the loader begins with
  * DIR64 relocations - every stored code pointer, i.e. every function only a
                        vtable/callback table names
  * E8/E9 rel32 scan  - direct call and tail-jump targets, which finds the
                        leaf functions .pdata omits
  * rip-relative lea  - addresses of functions that are stored and called
                        later, which nothing calls directly

A candidate that lands inside a .pdata function is a label, a switch arm or an
incremental-link thunk, not a function start; it is dropped. Candidates outside
.pdata are corroborated by decoding them, and their extent runs to the next
catalogue start (capped), which is where the function's own padding or switch
table ends.

Usage:
  python tools/catalog64.py <image.exe|dll> <out.txt> [--max-size N]
"""
import bisect
import struct
import sys

import pefile
from capstone import Cs, CS_ARCH_X86, CS_MODE_64
from capstone.x86 import X86_OP_IMM

PE32_PLUS = 0x20B

COND_JUMPS = {
    'je', 'jne', 'jz', 'jnz', 'ja', 'jae', 'jb', 'jbe',
    'jg', 'jge', 'jl', 'jle', 'js', 'jns', 'jo', 'jno', 'jp', 'jnp',
    'jcxz', 'jecxz', 'jrcxz', 'loop', 'loope', 'loopz', 'loopne', 'loopnz',
}
UNCOND_JUMPS = {'jmp'}
RETS = {'ret', 'retn', 'retf', 'iretd', 'iretq'}

# Instructions a compiler does not emit in ordinary code. A decode that meets
# one before its terminator is data.
FORBIDDEN = {
    'int3', 'ud2', 'hlt', 'in', 'out', 'insb', 'insw', 'insd', 'outsb', 'outsw',
    'outsd', 'cli', 'sti', 'invlpg', 'invd', 'wbinvd', 'lgdt', 'lidt', 'lldt',
    'ltr', 'lmsw', 'clts', 'rdmsr', 'wrmsr', 'rdpmc', 'rdtscp', 'swapgs',
    'syscall', 'sysret', 'sysenter', 'sysexit', 'arpl', 'bound', 'into',
    'daa', 'das', 'aaa', 'aas', 'salc', 'sldt', 'str', 'lsl', 'lar',
}

MAX_SCAN = 0x4000          # bytes decoded from one block before giving up


class Reader:
    def __init__(self, pe, raw):
        self.pe = pe
        self.base = pe.OPTIONAL_HEADER.ImageBase
        self.raw = raw
        self.sections = []
        for s in pe.sections:
            self.sections.append((
                s.Name.rstrip(b'\x00').decode('latin-1'),
                self.base + s.VirtualAddress,
                max(s.Misc_VirtualSize, s.SizeOfRawData),
                s.PointerToRawData,
                s.SizeOfRawData,
                s.Characteristics,
            ))

    def section(self, va):
        for s in self.sections:
            if s[1] <= va < s[1] + s[2]:
                return s
        return None

    def read_va(self, va, n):
        s = self.section(va)
        if s is None:
            return b''
        _name, sva, _vsize, raw_off, raw_size, _ch = s
        off = raw_off + (va - sva)
        avail = min(n, max(0, raw_size - (va - sva)))
        return self.raw[off:off + avail]

    def is_code(self, va):
        s = self.section(va)
        return s is not None and bool(s[5] & 0x20000000)   # MEM_EXECUTE


def parse_pdata(pe, reader):
    """start VA -> end VA for every .pdata entry (first entry per start wins).

    Chained entries (UNW_FLAG_CHAININFO) describe a fragment of the same
    function; taking each begin's furthest end keeps a fragment from cutting
    its parent short.
    """
    pd = pe.OPTIONAL_HEADER.DATA_DIRECTORY[3]
    out = {}
    if not pd.VirtualAddress or not pd.Size:
        return out
    start = reader.base + pd.VirtualAddress
    blob = reader.read_va(start, pd.Size)
    for i in range(len(blob) // 12):
        begin, end, _unwind = struct.unpack_from('<III', blob, i * 12)
        if not begin:
            continue
        b, e = reader.base + begin, reader.base + end
        if b not in out or e > out[b]:
            out[b] = e
    return out


def parse_exports(pe, reader):
    out = {}
    if not hasattr(pe, 'DIRECTORY_ENTRY_EXPORT'):
        return out
    for sym in pe.DIRECTORY_ENTRY_EXPORT.symbols:
        if not sym.address:
            continue                      # forwarded export, not code here
        out.setdefault(reader.base + sym.address, sym.name.decode('latin-1') if sym.name else
                       'sub_%X_ord%d' % (reader.base + sym.address, sym.ordinal))
    return out


def parse_reloc_code_pointers(pe, reader, lo, hi):
    """VAs in [lo,hi) that a DIR64 relocation points at (stored code pointers)."""
    rd = pe.OPTIONAL_HEADER.DATA_DIRECTORY[5]
    out = set()
    if not rd.VirtualAddress or not rd.Size:
        return out
    blob = reader.read_va(reader.base + rd.VirtualAddress, rd.Size)
    off = 0
    while off < len(blob):
        page, blk = struct.unpack_from('<II', blob, off)
        if not blk or off + blk > len(blob):
            break
        for k in range((blk - 8) // 2):
            ent = struct.unpack_from('<H', blob, off + 8 + k * 2)[0]
            if (ent >> 12) != 10:         # IMAGE_REL_BASED_DIR64
                continue
            slot = reader.read_va(reader.base + page + (ent & 0xFFF), 8)
            if len(slot) < 8:
                continue
            v = struct.unpack_from('<Q', slot)[0]
            if lo <= v < hi:
                out.add(v)
        off += blk
    return out


def parse_direct_targets(reader, name, lo, hi):
    """Targets of E8/E9 rel32 bytes in the executable section `name`."""
    sec = next((s for s in reader.sections if s[0] == name), None)
    if sec is None:
        return set()
    _n, sva, _vsize, raw_off, raw_size, _ch = sec
    seg = reader.raw[raw_off:raw_off + raw_size]
    out = set()
    for j in range(len(seg) - 4):
        if seg[j] not in (0xE8, 0xE9):
            continue
        rel = struct.unpack_from('<i', seg, j + 1)[0]
        t = sva + j + 5 + rel
        if lo <= t < hi:
            out.add(t)
    return out


def parse_lea_targets(reader, name, lo, hi):
    """Targets of `lea reg, [rip + disp32]` (REX.W 8D, mod 00 rm 101) that land in .text: the address of a function
    that is stored and called later (a factory, a callback), which no E8/E9 and no relocation points at."""
    sec = next((s for s in reader.sections if s[0] == name), None)
    if sec is None:
        return set()
    _n, sva, _vsize, raw_off, raw_size, _ch = sec
    seg = reader.raw[raw_off:raw_off + raw_size]
    out = set()
    for j in range(len(seg) - 6):
        if seg[j] not in (0x48, 0x4C) or seg[j + 1] != 0x8D or (seg[j + 2] & 0xC7) != 0x05:
            continue
        rel = struct.unpack_from('<i', seg, j + 3)[0]
        t = sva + j + 7 + rel
        if lo <= t < hi:
            out.add(t)
    return out


def disasm_at(reader, va, limit):
    data = reader.read_va(va, min(MAX_SCAN, limit - va))
    if not data:
        return
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    for ins in md.disasm(data, va):
        yield ins


def probes_as_code(reader, va, lo, hi):
    """Does the stream at `va` decode as code that reaches a terminator?"""
    if not reader.is_code(va):
        return False
    first = reader.read_va(va, 1)
    if first == b'\xCC':
        return False
    seen = 0
    for ins in disasm_at(reader, va, hi):
        seen += 1
        mn = ins.mnemonic
        if mn in FORBIDDEN:
            return False
        if mn in RETS or mn in UNCOND_JUMPS or mn == 'int3':
            return True
        if seen >= 512:
            break
    return False





def head_boundaries(reader, va, hi):
    """Instruction start addresses of the straight-line run at `va` up to its first terminator, and where it ends."""
    marks = set()
    end = va
    for ins in disasm_at(reader, va, hi):
        marks.add(ins.address)
        end = ins.address + ins.size
        if ins.mnemonic in RETS or ins.mnemonic in UNCOND_JUMPS or ins.mnemonic == 'int3':
            break
    return marks, end


def build(path, max_size=0x10000):
    raw = open(path, 'rb').read()
    pe = pefile.PE(data=raw)
    if pe.OPTIONAL_HEADER.Magic != PE32_PLUS:
        raise SystemExit('not a PE32+ image (optional header magic %#x)'
                         % pe.OPTIONAL_HEADER.Magic)
    reader = Reader(pe, raw)
    text = next((s for s in reader.sections if s[0] == '.text'), None)
    if text is None:
        raise SystemExit('no .text section')
    lo, hi = text[1], text[1] + text[2]

    pdata = {s: e for s, e in parse_pdata(pe, reader).items() if lo <= s < hi}
    exports = parse_exports(pe, reader)
    reloc = parse_reloc_code_pointers(pe, reader, lo, hi)
    direct = parse_direct_targets(reader, '.text', lo, hi)
    leas = parse_lea_targets(reader, '.text', lo, hi)
    entry = reader.base + pe.OPTIONAL_HEADER.AddressOfEntryPoint

    print('[*] %s: base %#x, .text %#x-%#x' % (path, reader.base, lo, hi))
    print('[*] .pdata %d, exports %d, DIR64 code pointers %d, E8/E9 targets %d, rip-relative lea targets %d'
          % (len(pdata), len(exports), len(reloc), len(direct), len(leas)))

    pstarts = sorted(pdata)

    def inside_pdata(va):
        i = bisect.bisect_right(pstarts, va) - 1
        return i >= 0 and pdata[pstarts[i]] > va

    seeds = set(exports) | reloc | direct | leas
    if lo <= entry < hi:
        seeds.add(entry)
    seeds = {s for s in seeds if lo <= s < hi and not inside_pdata(s)}

    accepted = {}     # start -> size
    for s in pstarts:
        size = min(pdata[s], hi) - s
        if size > 0:
            accepted[s] = size

    accepted_starts = sorted(accepted)
    rejected = 0
    heads = {}        # discovered start -> (instruction starts, end of its first run)
    for s in sorted(seeds):
        if s in accepted or inside_pdata(s):
            continue
        # A seed that earlier accepted leaf code already covers is a label,
        # not a start.
        i = bisect.bisect_right(accepted_starts, s) - 1
        if i >= 0 and accepted_starts[i] + accepted[accepted_starts[i]] > s:
            continue
        # A raw E8/E9 byte can sit inside another instruction. A seed that falls inside the first run of the
        # previous discovered start but not on one of its instruction boundaries is such a false positive.
        j = bisect.bisect_left(accepted_starts, s) - 1
        if j >= 0 and accepted_starts[j] in heads:
            marks, hend = heads[accepted_starts[j]]
            if s < hend and s not in marks:
                rejected += 1
                continue
        if not probes_as_code(reader, s, lo, hi):
            rejected += 1
            continue
        heads[s] = head_boundaries(reader, s, hi)
        accepted[s] = 0        # extent filled in below
        bisect.insort(accepted_starts, s)

    for s in accepted_starts:
        if accepted[s]:
            continue
        i = bisect.bisect_right(accepted_starts, s)
        nxt = accepted_starts[i] if i < len(accepted_starts) else hi
        # Run to the next start, which is where this function's padding or
        # switch table ends. Never past it: that would lift the next body a
        # second time under this one.
        size = max(0, min(nxt, hi) - s)
        accepted[s] = min(size, max_size)

    print('[*] accepted %d functions (%d .pdata, %d discovered; %d candidates rejected)'
          % (len(accepted), len(pdata), len(accepted) - len(pdata), rejected))
    return accepted, exports


def main():
    argv = sys.argv[1:]
    max_size = 0x10000
    if '--max-size' in argv:
        i = argv.index('--max-size')
        max_size = int(argv[i + 1], 0)
        del argv[i:i + 2]
    if len(argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    image, out = argv
    accepted, exports = build(image, max_size)
    with open(out, 'w') as f:
        for s in sorted(accepted):
            name = exports.get(s, 'sub_%X' % s)
            f.write('0x%X 0x%X %s\n' % (s, accepted[s], name))
    print('[*] wrote %d functions to %s' % (len(accepted), out))


if __name__ == '__main__':
    main()
