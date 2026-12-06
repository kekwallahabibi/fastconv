---
name: buildlatest
description: Build the current fastconv Linux x86_64 COSMIC GUI with NVENC enabled, strip it, and add a uniquely named release beside the existing binaries in apps/linux-cosmic/target/release.
---

# Build the latest Linux GUI release

This is a project-only release skill. Build the **currently checked-out commit**
without switching branches, resetting files, or modifying tracked source.

## Automated workflow

From the repository root, run:

```sh
bash .agents/skills/buildlatest/scripts/build-latest.sh
```

The script:

1. runs the root and standalone-app verification suites;
2. builds `apps/linux-cosmic` in release mode with the `nvenc` feature;
3. uses a separate Cargo target directory so the existing
   `target/release/fastconv-cosmic` binary is **not overwritten**;
4. strips the new executable and installs it as
   `target/release/fastconv-cosmic-YYYYMMDD-HHMMSS`;
5. verifies that it is a stripped x86-64 ELF executable;
6. briefly launches it when a graphical session is available; and
7. prints the artifact path, size, and SHA-256 digest.

Do not replace the date-stamped release if that path already exists; the
script chooses a unique suffix instead.

## Source and safety rules

- Report the commit and branch used for the build.
- Do not pull, checkout, reset, clean, stash, or otherwise change the user's
  worktree. If the tree is dirty, say that the binary includes those local
  changes.
- The dated artifact is the new release. Keep the old
  `target/release/fastconv-cosmic` file untouched.
- A missing NVIDIA GPU does not prevent compiling the NVENC-enabled binary,
  but report that runtime GPU/NVENC validation was not possible. Never claim
  hardware acceleration without runtime evidence.
- Do not commit or push generated release binaries unless the user explicitly
  asks for that.
