---
name: buildlatest
description: Build the current fastconv Linux x86_64 COSMIC GUI both with and without NVENC support, strip both, and add uniquely named releases beside the existing binaries in apps/linux-cosmic/target/release.
---

# Build the latest Linux GUI releases

This is a project-only release skill. Build the **currently checked-out commit**
without switching branches, resetting files, or modifying tracked source.

## Automated workflow

From the repository root, run:

```sh
bash .agents/skills/buildlatest/scripts/build-latest.sh
```

The script:

1. runs the root and standalone-app verification suites (the GUI must
   type-check with and without the `nvenc` feature);
2. builds `apps/linux-cosmic` in release mode **twice**: once with the `nvenc`
   feature and once with the default feature set (no NVENC);
3. uses a separate Cargo target directory so the existing
   `target/release/fastconv-cosmic` binary is **not overwritten**;
4. strips each executable and installs them as
   `target/release/fastconv-cosmic-YYYYMMDD-HHMMSS-nvenc` and
   `target/release/fastconv-cosmic-YYYYMMDD-HHMMSS-no-nvenc`;
5. verifies that each one is a stripped x86-64 ELF executable;
6. briefly launches each when a graphical session is available; and
7. prints both artifact paths, sizes, and SHA-256 digests.

Do not replace a date-stamped release if that path already exists; the
script chooses a unique suffix instead.

## Source and safety rules

- Report the commit and branch used for the build.
- Do not pull, checkout, reset, clean, stash, or otherwise change the user's
  worktree. If the tree is dirty, say that the binaries include those local
  changes.
- The dated artifacts are the new releases. Keep the old
  `target/release/fastconv-cosmic` file untouched.
- A missing NVIDIA GPU does not prevent compiling the NVENC-enabled binary,
  but report that runtime GPU/NVENC validation was not possible. Never claim
  hardware acceleration without runtime evidence.
- **Host pinning:** run only on botop1-HP (display + NVMe + Ethernet; GUI slices are botop1-only per AGENTS.md topology rules). Never run concurrently with a `$benchmark` thread on SCHWARZBAER2 — different hosts, but the queue serialises GUI-release builds after merge (`$queue-features` runs it last).
- Do not commit or push generated release binaries unless the user explicitly
  asks for that.
