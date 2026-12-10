# x86-recomp-lifter: notes for agents

Static recompilation of 32-bit x86 Windows executables and DLLs to C: function discovery aids for MSVC images, the
checked lift on a vendored pcrecomp, and whole-program passes over the lifted C (call protocol, x87 stack in locals,
coverage). See `README.md` for the tools and a typical pipeline.

## How it is used and tested

A game repository keeps its own lift driver around `tools/lift_game.py` (`collect_functions`, `emit_functions`,
`emit_dispatch`) and its module list in `config/modules.json`. The tools here read and write the game's tree
(`generated/`, `config/`, `build/`, `android/game/build.json` for the `edition` tag), found two folders up or at
`PORT_GAME_ROOT`.

```powershell
python -m unittest tests.test_x87_slots tests.test_audit_traps tests.test_function_coverage
```

The real test of a lifter change is a game: re-lift its modules and compare the generated C and reports (a change
meant to be neutral must give byte-identical output), then build and run it.

## Rules specific to the lifter

- **Exactness first.** The lift rejects bodies it cannot lift exactly rather than emitting something approximate;
  keep that property. A fix for one instruction form needs a test.
- **pcrecomp is vendored and pinned.** `reference/pcrecomp/` is a snapshot of the fork (Plastiquewind/pcrecomp,
  branch `android-port-fixes`), with every file's SHA-256 in `dependencies-lifter.json`. Change it on the fork first,
  then update the snapshot and its pins together. Upstream stores many files with CRLF: keep line endings as they are
  (`core.autocrlf=false`), or the pins break.
- **Plans belong to one game.** Call-protocol summaries and x87 plans carry the game's `edition` tag and are refused
  for another; keep that check. Game-specific addresses or hooks never go into these tools; a game's driver extends
  them instead (for example through `CheckedLifter.after`).
- Long analyses (`call_protocol.py`, `x87_locals.py`: about 15 minutes each on a large game) run in the background.

## Rules for every change here

- **Name no game and no port.** This repository is shared by every port built on it. Code, comments, tests,
  examples and docs say "the game"; everything about a particular game lives in that game's repository. The only
  exceptions are the existing credits in `README.md` and `THIRD_PARTY_NOTICES.md`. Before committing, search the diff
  for the names of the games you know about.
- **It lives inside game repositories.** Game repositories hold this one as a git submodule at `ext/x86-recomp-lifter`, and its
  tools find the game repository two folders up or at `PORT_GAME_ROOT`. Test a change from a game repository that
  holds it (the android-port-template, or a real port), and keep game-repository changes out of the same commit: commit
  inside the submodule, then the game commits the new pin separately.
- **Publishing is the maintainer's call.** Commit locally; pushing to the shared repository, tags and releases happen
  only on request.
- Write documentation in plain English prose.

The architecture and pitfalls shared by every port, and agent skills for the whole workflow, are in
[android-port-devkit](https://github.com/Plastiquewind/android-port-devkit).
