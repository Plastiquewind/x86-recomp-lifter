"""Relocate PE32 or PE32+ images without rewriting import tables or unrelated bytes.

An image that shares its preferred base with another (the usual case for a set
of DLLs linked at 0x10000000 or 0x180000000) has to move before both can be
loaded. `pefile`'s own write rewrites the import thunks as a side effect, so this
touches only the relocation sites and the ImageBase field.

PE32 uses IMAGE_REL_BASED_HIGHLOW (type 3, 4 bytes); PE32+ uses
IMAGE_REL_BASED_DIR64 (type 10, 8 bytes). Both are applied the same way, with the
width the image's optional header says.
"""
import hashlib
import struct

import pefile

HIGHLOW = 3
DIR64 = 10

PE32 = 0x10B
PE32_PLUS = 0x20B


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def image_kind(pe):
    """(relocation type, value width, base mask) for the image's optional header."""
    magic = pe.OPTIONAL_HEADER.Magic
    if magic == PE32:
        return HIGHLOW, 4, 0xFFFFFFFF
    if magic == PE32_PLUS:
        return DIR64, 8, 0xFFFFFFFFFFFFFFFF
    raise ValueError(f"Unsupported optional-header magic {magic:#x}")


def relocation_sites(raw):
    """Parse only relocations: full pefile write also rewrites import thunks.

    Returns (pe, sites, padding, reloc_type, width) where sites are
    (rva, file offset) pairs and padding is the number of ABSOLUTE entries.
    """
    pe = pefile.PE(data=raw, fast_load=True)
    if pe.FILE_HEADER.Machine not in (0x14C, 0x8664):
        raise ValueError(f"Relocation requires an i386 or x86-64 image, not {pe.FILE_HEADER.Machine:#x}")
    reloc_type, width, _mask = image_kind(pe)
    pe.parse_data_directories(directories=[5])
    if not hasattr(pe, "DIRECTORY_ENTRY_BASERELOC"):
        raise ValueError("Missing relocation directory")
    sites, padding = [], 0
    for block in pe.DIRECTORY_ENTRY_BASERELOC:
        for entry in block.entries:
            if entry.type == 0:
                padding += 1
                continue
            if entry.type != reloc_type:
                raise ValueError(f"Unsupported relocation type {entry.type} for this image (expected {reloc_type})")
            section = pe.get_section_by_rva(entry.rva)
            if section is None or entry.rva + width > section.VirtualAddress + section.SizeOfRawData:
                raise ValueError("Relocation target is not backed by the image's section bytes")
            offset = pe.get_offset_from_rva(entry.rva)
            if offset + width > len(raw):
                raise ValueError("Truncated relocation target")
            sites.append((entry.rva, offset))
    offsets = sorted(offset for _, offset in sites)
    if any(a + width > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Duplicate or overlapping relocation targets")
    return pe, sites, padding, reloc_type, width


def rebase_image(raw, new_base):
    pe, sites, padding, reloc_type, width = relocation_sites(raw)
    old_base = pe.OPTIONAL_HEADER.ImageBase
    span = pe.OPTIONAL_HEADER.SizeOfImage
    if type(new_base) is not int or new_base < 0 or new_base & 0xFFFF:
        raise ValueError("Private base must be aligned to 64 KiB")
    if width == 4 and new_base + span > 0x100000000:
        raise ValueError("Private base must fit PE32's 4 GiB address space")
    mask = 0xFFFFFFFF if width == 4 else 0xFFFFFFFFFFFFFFFF
    output = bytearray(raw)
    delta = new_base - old_base
    for _rva, offset in sites:
        value = struct.unpack_from("<I" if width == 4 else "<Q", raw, offset)[0]
        struct.pack_into("<I" if width == 4 else "<Q", output, offset, (value + delta) & mask)
    base_offset = pe.OPTIONAL_HEADER.get_field_absolute_offset("ImageBase")
    struct.pack_into("<I" if width == 4 else "<Q", output, base_offset, new_base)
    fixups = {HIGHLOW: "highlow_fixups", DIR64: "dir64_fixups"}
    meta = {
        "original_base": hex(old_base),
        "base": hex(new_base),
        "span": hex(span),
        "delta": delta,
        "relocation_type": reloc_type,
        "highlow_fixups": len(sites) if reloc_type == HIGHLOW else 0,
        "dir64_fixups": len(sites) if reloc_type == DIR64 else 0,
        "absolute_padding": padding,
        "imagebase_file_offset": base_offset,
        "original_sha256": sha256(raw),
        "rebased_sha256": sha256(output),
    }
    return bytes(output), meta
