"""Rebase tests for PE32 and PE32+, built from scratch so they carry no game image.

The property that matters is that `rebase_image` moves the ImageBase field and
exactly the relocation sites, and nothing else: rebasing away and back has to
reproduce the input byte for byte. A real image also has an import directory
whose IAT `pefile`'s own write would rewrite, so the tests put a fake import
directory in range and check it is untouched.
"""
import importlib.util
import struct
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "pe_rebase", Path(__file__).resolve().parents[1] / "tools/pe_rebase.py")
pe_rebase = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe_rebase)

TEXT_RVA = 0x1000
RELOC_RVA = 0x1080          # inside .text, one block, one entry
IMAGE_DELTA_OFF = 0x1010    # the relocated qword/dword

PE32 = 0x10B
PE32_PLUS = 0x20B


def make_image(magic, base):
    """A minimal one-section image with a relocation directory and one fixup.

    Layout: 0x200 bytes of headers, .text at RVA 0x1000 backed by 0x200 file
    bytes at offset 0x200. The relocation block lives inside .text so the
    rebaser's "target must be section-backed" check applies.
    """
    plus = magic == PE32_PLUS
    opt_size = 0xF0 if plus else 0xE0
    dd_off = 0x70 if plus else 0x60
    size_of_image = 0x2000
    headers = 0x200

    out = bytearray(headers + 0x200)
    out[0:2] = b"MZ"
    struct.pack_into("<I", out, 0x3C, 0x40)
    out[0x40:0x44] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", out, 0x44,
                     0x8664 if plus else 0x14C, 1, 0, 0, 0, opt_size, 0x0022)

    opt = 0x58
    struct.pack_into("<HBB", out, opt, magic, 14, 0)
    struct.pack_into("<I", out, opt + 0x04, 0x200)          # SizeOfCode
    struct.pack_into("<III", out, opt + 0x10, TEXT_RVA, TEXT_RVA,
                     (TEXT_RVA + 0x200) if plus else 0x2000)
    if plus:
        struct.pack_into("<Q", out, opt + 0x18, base)
        struct.pack_into("<IHH", out, opt + 0x20, 0x1000, 6, 0)
        struct.pack_into("<HHHH", out, opt + 0x2C, 0, 0, 6, 0)
        struct.pack_into("<II", out, opt + 0x34, 0, size_of_image)
        struct.pack_into("<II", out, opt + 0x3C, headers, 0)
        struct.pack_into("<HHI", out, opt + 0x44, 3, 0x8160, 0)
    else:
        struct.pack_into("<I", out, opt + 0x18, 0x2000)     # BaseOfData
        struct.pack_into("<I", out, opt + 0x1C, base)
        struct.pack_into("<IHH", out, opt + 0x20, 0x1000, 6, 0)
        struct.pack_into("<HHHH", out, opt + 0x2C, 0, 0, 6, 0)
        struct.pack_into("<II", out, opt + 0x34, 0, size_of_image)
        struct.pack_into("<II", out, opt + 0x3C, headers, 0)
        struct.pack_into("<HHI", out, opt + 0x44, 3, 0x8140, 0)
    struct.pack_into("<I", out, opt + (0x6C if plus else 0x5C), 16)
    struct.pack_into("<II", out, opt + dd_off + 5 * 8, RELOC_RVA, 12)

    sec = 0x58 + opt_size
    out[sec:sec + 8] = b".text\x00\x00\x00"
    struct.pack_into("<IIII", out, sec + 8, 0x200, TEXT_RVA, 0x200, 0x200)
    struct.pack_into("<I", out, sec + 36, 0x60000020)

    text = headers
    out[text:text + 4] = b"\xc3\x90\x90\x90"                 # ret; nop; nop; nop
    rtype = 10 if plus else 3
    # Relocation block at RVA 0x1080: page, block size, one entry.
    rb = text + (RELOC_RVA - TEXT_RVA)
    struct.pack_into("<II", out, rb, TEXT_RVA, 12)
    struct.pack_into("<H", out, rb + 8, (rtype << 12) | (IMAGE_DELTA_OFF - TEXT_RVA))
    # The relocated pointer itself.
    struct.pack_into("<Q" if plus else "<I", out, text + (IMAGE_DELTA_OFF - TEXT_RVA),
                     (base + 0x1234) & (0xFFFFFFFFFFFFFFFF if plus else 0xFFFFFFFF))
    # A fake import directory: 20 bytes named at RVA 0x1110, so a writer that
    # rewrites imports has bytes to change.
    out[text + 0x100:text + 0x110] = b"import-table-data"
    return bytes(out)


class RebaseTest(unittest.TestCase):
    def test_pe32_plus_roundtrip(self):
        raw = make_image(PE32_PLUS, 0x180000000)
        moved, meta = pe_rebase.rebase_image(raw, 0x200000000)
        self.assertEqual(meta["relocation_type"], pe_rebase.DIR64)
        self.assertEqual(meta["dir64_fixups"], 1)
        self.assertEqual(meta["highlow_fixups"], 0)
        # ImageBase is at optional-header offset 0x18, after the 0x58 header.
        self.assertEqual(struct.unpack_from("<Q", moved, 0x58 + 0x18)[0], 0x200000000)
        self.assertEqual(struct.unpack_from("<Q", moved, 0x200 + 0x10)[0],
                         0x200001234)
        back, _ = pe_rebase.rebase_image(moved, 0x180000000)
        self.assertEqual(back, raw)

    def test_pe32_roundtrip_keeps_import_bytes(self):
        raw = make_image(PE32, 0x00400000)
        moved, meta = pe_rebase.rebase_image(raw, 0x10000000)
        self.assertEqual(meta["relocation_type"], pe_rebase.HIGHLOW)
        self.assertEqual(meta["highlow_fixups"], 1)
        self.assertEqual(meta["dir64_fixups"], 0)
        self.assertEqual(struct.unpack_from("<I", moved, 0x58 + 0x1C)[0], 0x10000000)
        self.assertEqual(struct.unpack_from("<I", moved, 0x200 + 0x10)[0],
                         0x10001234)
        self.assertEqual(moved[0x300:0x311], b"import-table-data")
        back, _ = pe_rebase.rebase_image(moved, 0x00400000)
        self.assertEqual(back, raw)

    def test_alignment_and_pe32_address_space(self):
        with self.assertRaises(ValueError):
            pe_rebase.rebase_image(make_image(PE32_PLUS, 0x180000000), 0x200000001)
        with self.assertRaises(ValueError):
            pe_rebase.rebase_image(make_image(PE32, 0x00400000), 0x100000000)

    def test_unsupported_section_entry_is_rejected(self):
        raw = bytearray(make_image(PE32_PLUS, 0x180000000))
        # Swap the only entry from DIR64 (10) to HIGHADJ (4).
        struct.pack_into("<H", raw, 0x200 + (RELOC_RVA - TEXT_RVA) + 8, (4 << 12) | 0x10)
        with self.assertRaises(ValueError):
            pe_rebase.rebase_image(bytes(raw), 0x200000000)


if __name__ == "__main__":
    unittest.main()
