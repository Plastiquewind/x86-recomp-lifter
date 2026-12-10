# x86-recomp-lifter

Static recompilation of 32-bit x86 Windows executables and DLLs to C: function discovery aids for MSVC images,
the checked x86-to-C lift built on [pcrecomp](https://github.com/sp00nznet/pcrecomp), and whole-program passes over
the lifted code that make it fast enough to run natively on ARM64. The C it writes is compiled together with a
compatibility host (for Android: [android-win32-d3d9-host](https://github.com/Plastiquewind/android-win32-d3d9-host)).

It comes from phys-winner's The Void, Heroes V and Unreal Tournament 3 ports and was made game-independent in the
[Batman: Arkham City Android port](https://github.com/Plastiquewind/BatmanArkhamCityRecomp), its first user.
GPL-3.0-or-later for this repository's tools (`LICENSE`); the vendored pcrecomp is MIT (`THIRD_PARTY_NOTICES.md`).

## What is here

| Path | What |
| --- | --- |
| `tools/lift_game.py` | The checked lift: decodes each catalogued function with pcrecomp's disassembler and lifter, rejects bodies it cannot lift exactly, and writes per-module C (`emit_functions`, `emit_dispatch`) |
| `tools/augment_catalog.py`, `tools/gap_seeds.py` | Function discovery aids for an MSVC image: vtable slot targets added to a `disasm32` catalog, and function starts in gaps after int3/nop padding |
| `tools/pe_rebase.py` | Relocating a PE32 image to another base without touching imports or unrelated bytes (DLLs that share a preferred base) |
| `tools/call_protocol.py` | Whole-program call-boundary analysis: which flags and guest registers each function reads on entry and which its callers read after it returns |
| `tools/protocol_transform.py` | Applies that summary to the generated bodies: guest registers in C locals, only the live ones written back at calls |
| `tools/volatile_liveness.py` | Which volatile registers callers read after each call, for exact host replacements of lifted bodies |
| `tools/x87_slots.py`, `tools/x87_locals.py` | The x87 stack in C locals instead of the global window, where the stack depth is static: bit-identical results |
| `tools/function_coverage.py` + `function_coverage_runtime.[ch]` | Optional exact function-entry coverage for a build: which lifted functions ran |
| `tools/audit_traps.py` | Counts the explicit lift traps (`void_lift_trap`) left in generated C |
| `reference/pcrecomp/` | The pcrecomp tools the lift uses: upstream `904ac31` plus the fixes on [Plastiquewind/pcrecomp](https://github.com/Plastiquewind/pcrecomp) branch `android-port-fixes`; every file hash-pinned in `dependencies-lifter.json` |

## How a game uses it

Add it as a git submodule at `ext/x86-recomp-lifter`:

```powershell
git submodule add https://github.com/Plastiquewind/x86-recomp-lifter.git ext/x86-recomp-lifter
git submodule update --remote ext/x86-recomp-lifter   # later: move the pin to the latest main, then commit it
```

Fixes made from a game are committed inside `ext/x86-recomp-lifter` (switch it to `main` first; a submodule starts on a
detached HEAD) and pushed here before the game commits the new pin.

The game repository keeps its own driver (in the Arkham City port, `tools/lift_arkham.py` and `tools/make_catalogs.py`)
with the module list, bases and image hashes in `config/modules.json`, and the function catalogs it makes from its
analysis. The tools here read and write the game's tree: `generated/` (the lifted C), `config/modules.json`,
`build/` (summaries, plans) and `android/game/build.json` (its `edition` tag, carried by summaries and plans so that
another game's are refused). They find the game two folders up, or at `PORT_GAME_ROOT`.

A typical pipeline:

```powershell
$T = "ext/x86-recomp-lifter/reference/pcrecomp/tools"
python $T/pe/pe_analyze.py game.exe --json analysis/pe_analysis.json
python $T/cpp/rtti.py game.exe -o analysis/rtti.json
python $T/cpp/vtable_scan.py game.exe -o analysis/vtables.json
python $T/disasm/disasm32.py game.exe -o analysis/functions.json
python ext/x86-recomp-lifter/tools/augment_catalog.py game.exe analysis/functions.json analysis/vtables.json -o analysis/functions_aug.json
python ext/x86-recomp-lifter/tools/gap_seeds.py game.exe analysis/functions_aug.json -o analysis/seeds_gaps.json
# the game's driver: catalogs, then lift_game.collect_functions / emit_functions per module into generated/
python ext/x86-recomp-lifter/tools/call_protocol.py --out build/call-protocol/summary.json   # after the lift
```

The game's build applies the protocol summary and the x87 plan while it compiles the generated C.

## Tests

```powershell
python -m unittest tests.test_x87_slots tests.test_audit_traps tests.test_function_coverage
```
