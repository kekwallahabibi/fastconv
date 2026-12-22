# fastconv — Subsystem & Review-Prevention Rules (`RULES.md`)

> Synthesized from 1,014+ CodeRabbit inline threads, 95 CodeRabbit review bodies, 76 Macroscope items, 26 NAS Verifier reports, and 136 T3 OCR/audit threads across PRs #1–#110.
> Complements [`AGENTS.md`](AGENTS.md) Hard Invariants #1–#11 with concrete, verifiable pass/fail rules.
> Provenance tags: `[CR]` CodeRabbit, `[MS]` Macroscope, `[OCR]` Agent OCR/Audits, `[Verifier]` Phase-B Behavioral Verifiers. Read the **Required Sections** for every touched path *before coding* and *before PR handoff*.

## Quick Lookup: Path / Subsystem → Required Sections

| Path / Subsystem | Required Sections |
| :--- | :--- |
| `crates/domain` | `R-MEM-01..02`, `R-CORE-01,04`, `R-MEDIA-04..05`, `R-BUILD-01,05` |
| `crates/probe` | `R-MEM-01..04,06..07`, `R-CORE-01,04`, `R-CODEC-02,04..05`, `R-MEDIA-02,04..05`, `R-IO-01..04`, `R-CLI-02`, `R-GPU-03` |
| `crates/pipeline` | `R-MEM-01..07`, `R-CORE-01..04`, `R-CODEC-01..05`, `R-MEDIA-01..05`, `R-IO-01..04`, `R-BUILD-01..02,05` |
| `crates/deps/fc-*` | `R-MEM-01..05,07`, `R-CORE-01,04`, `R-CODEC-01..04`, `R-IO-01`, `R-BUILD-01..02` |
| `crates/filters` | `R-MEM-01..02,06..07`, `R-CORE-01`, `R-CODEC-04`, `R-MEDIA-01,04`, `R-BUILD-02,05` |
| `crates/pipeline/src/gpu` | `R-MEM-01,03,06`, `R-CORE-02..03`, `R-CODEC-04`, `R-MEDIA-01`, `R-GPU-01..03`, `R-BUILD-02,05` |
| `crates/ffi` | `R-MEM-01,06`, `R-CORE-01,03`, `R-MEDIA-04`, `R-IO-01,04`, `R-GPU-03..05`, `R-BUILD-01,05` |
| `crates/cli`, `crates/fx-cli` | `R-MEM-06`, `R-MEDIA-04..05`, `R-IO-01..02,04`, `R-CLI-01..02`, `R-BUILD-02,05` |
| `apps/linux-cosmic` | `R-MEM-03,07`, `R-CORE-03`, `R-IO-02`, `R-COSMIC-01..03`, `R-BUILD-01,03,05` |
| `apps/android` | `R-CORE-01,03..04`, `R-CODEC-01`, `R-IO-03..04`, `R-GPU-04..05`, `R-ANDROID-01..07`, `R-BUILD-02..05` |
| `xtask`, `.github`, `**/Cargo.toml` | `R-MEM-07`, `R-IO-03`, `R-CLI-01`, `R-BUILD-01..05` |
| *any path changed during `$babysit`* | `R-PROC-01` |

---

## 1. Memory Budgets, Allocations & DoS Defense (`R-MEM-01`..`R-MEM-07`)

### `R-MEM-01`: Unified peak-coexisting & retained-capacity accounting
- **Rule:** Charge every simultaneously live buffer—source, filter dest, deinterleave/resizer scratch, backup canvas (`Previous`), codec internals (`rav1e`/`rubato`/`fast_image_resize`), 2× `Vec::push` growth, and retained `.capacity()` (never `.len()`)—against one shared cap *before* allocating; release/shrink on `?` error and cross-item reset. Charge a resampler/codec engine's retained working set (history, planar snapshots, tables, plans) next to the caller's staging buffers, using a sizing method exposed by the engine rather than guessing; check the preflight bound *before* construction and re-check the exact peak (including buffers that only grow during streaming) before the first process call. Charge the caller-owned filter output buffer too — per-piece feed output *and* the `finish()` flush (a slowdown expands one chunk many times), at retained capacity, with a hard cap enforced on the buffer — and size each coexisting owner's internal cap from the shared remainder after the other's admitted peak, never grant both the full cap. Stream end-of-stream tails in bounded blocks through the next stage instead of accumulating them against a per-push allowance: an aggregate tail (delayed audio + partial final hop) can exceed any single-block allowance after every push was admitted. Reserve that drain block at exact capacity (per-frame growth capacity is live alongside the remix output), charge the passthrough+remix transient on identity/same-rate paths too, and sweep every sibling-workspace adapter when a trait gains a sizing bound — an identity default silently mis-bounds any expanding adapter that does not override it. Report the same admitted footprint downstream that admission charged, per branch: working-set introspection that over-reports one branch shrinks the next owner's constructor cap below its declared workspace even though admission passed. Enforce a callee's retained output-buffer capacity at the boundary, not only its appended length: a filter can reserve past its declared peak in the caller's Vec and silently coexist over budget.
- **Prevents:** Bypassing `PixelPool`/`ANIM_MEMORY_LIMIT` via `1×1`/compressed-byte estimates, unbudgeted `f32`+`i32` copies, TLS leaks across batches, 96k-sample retained capacity failing small jobs, engine state sitting outside the admission cap, stretched filter output overshooting the shared budget during resampling, and conversions discarded at end of stream by an unholdable accumulated tail.
- **Provenance:** `[CR]` PR #6, #17–#18, #22, #26, #30, #32–#34, #36–#37, #41, #43–#44, #48, #51–#54, #56–#57, #68, #76, #87, #103–#104, #106, #108, #110, #115 (filter-output charge + bounded tail drain + exact drain/remix capacity checks + GUI adapter sweep + admitted-footprint consistency, rounds 1–12); `[MS]` PR #76; `[OCR]` PR #52, #56, #76, `fc-resize`; `[Verifier]` `dep-tiff-f13`, `dep-zenavif-parse` (80+ items).

### `R-MEM-02`: Fallible allocations & step-bounded growth
- **Rule:** Always use `try_reserve`/`try_reserve_exact` on media/packet buffers; NEVER call infallible `Vec::resize`, `to_vec`, `vec![]`, or `shrink_to_fit()` on untrusted media. Grow variable packet `Vec`s in bounded steps (doubling `< 1 MiB`, fixed `1 MiB` steps above) and compact before retaining. Charge expanded tables, index structures (hash sets/maps) and every simultaneously live vector (e.g. sample ranges + frames) against the peak cap *before* reserving, and surface an index/table reservation failure as an error instead of reporting the indexed data as absent. Cap *derived* DSP/table geometry (kernel radius, tap count, per-chunk output frames) from untrusted rate/channel ratios at construction and return an error for absurd values instead of sizing history or output buffers from them. Reserve a bit/packet writer's backing buffer once with `try_reserve`, then never allocate while writing: latch an overflow and fail at `finish`/`into_bytes` instead of discarding the reservation result and growing infallibly mid-write. Size a whole packet from a checked total (header fields + payload + framing) and `try_reserve_exact` it once before copying; build Huffman/codebook trees with a heap, never repeated `Vec::remove` scans with per-merge clones.
- **Prevents:** Allocator `SIGABRT` on malformed streams, std `Vec` doubling overshooting `MJPEG_PACKET_CAP`, 600 tiny packets pinning 1 MiB each, a declared-but-unexpanded table bypassing the peak cap, and a crafted sample-rate ratio turning a small header into multi-GB resampler history or hours of tap work.
- **Provenance:** `[CR]` PR #5, #9, #104 (`fc-png`), #110 (`fc-jpeg-enc`, `video_streaming.rs`), #112 (`fc-avif-parse`), #124 (`fc-vorbis`); `[MS]` PR #76 (`audio.rs`); `[OCR]` PR #56 (`video_streaming.rs`), `fc-resize`, #115 (`fc-resample`), `fc-alac` (PR #120).

### `R-MEM-03`: Stream-abort bounds & single-handle `.take(LIMIT + 1)` reads
- **Rule:** Enforce frame, chunk, dimension, and byte caps *inside* scan/decode loops; never pair `metadata().len()` with `fs::read`. Count only inspected metadata bytes during skip-scans, separate metadata-only caps from decoded pixel caps (do NOT impose a 64 MiB still cap in `fc-png` that breaks 4K+ stills), treat exact-EOF scan completion as valid still, distinguish `ScanBudgetExhausted` from `Unsupported`, and re-validate actual decoded frame dimensions before resize. In container parsers, cap every declared table count (`stsz`/`stss`/`stsc`/`stco`/`co64`/`stts`/`ctts`/`elst`, attachment count, packet index) and validate it against the actual box payload *before* reserving, share one entry budget across all tracks, and bound recursive element nesting (EBML `ChapterAtom`) with an explicit depth cap.
- **Prevents:** 16 GiB GIF/header `vec!` bombs, TOCTOU `fs::read` OOMs, full pixel decode during probes, dropping valid large media on scan budget expiry, a 16-byte `stsc` box looping 4.29 billion times into an infallible `Vec`, a tiny `moov` of many `trak`s multiplying per-table caps into tens of GB, and stack exhaustion from nested chapters.
- **Provenance:** `[CR]` PR #11, #17, #29, #44, #48, #57–#58, #60–#61, #64, #68; `[OCR]` PR #52, #56 (`video_codecs.rs`, `video_transcode.rs`), `dep-containr` (`fc-containr` mp4/mkv demux).

### `R-MEM-04`: Cumulative directory/IFD anti-aliasing & DAG visit caps
- **Rule:** Enforce one cumulative byte budget and overlap/alias rejection across ICO/TIFF IFD entries; cap derived vectors (`Vec<Block>`, `Vec<RawValue>`, `palette <= 1 << bpp`) before allocation; bound ISOBMFF `grid` DAG visits via `MAX_*_VISITS`, bound recursive container depth before descending, and resolve shared `idat` once; never call `try_reserve_exact` in per-segment loops; cache or charge duplicate strip/tile byte ranges.
- **Prevents:** Aliasing `u16::MAX` IFD entries to amplify 32 MiB to 16 GiB, `10^12`-visit `grid` bombs, stack exhaustion from re-entrant containers (CWE-674), and $O(N^2)$ 552 GiB Ogg segment copies.
- **Provenance:** `[CR]` PR #29, #35, #106 (`fc-tiff`), #112 (`fc-avif-parse`); `[OCR]` `fc-ico`, `fc-tiff`, `fc-ogg`, `fc-png`; `[Verifier]` `dep-tiff-f13`, `dep-zenavif-parse`.

### `R-MEM-05`: Streaming RAM parity on in-tree codec swaps
- **Rule:** Replacing streaming external crates (`png`, `tiff`, `jpeg-encoder`, `rusty_mp3`) with in-tree `fc-*` crates must preserve bounded strip/row/MCU streaming or update `PixelPool` admission in the same PR; distinguish per-row scratch `Limits` from high-res still caps. Preserve streaming parity on the encode side too: stage caller PCM in bounded chunks and drain encoder packets incrementally (never copy a whole multi-hundred-MB slice, never $O(N^2)$ `drain` from the front), and check a buffer cap before growing it (`try_reserve`, no infallible `extend` past the cap). Keep the replaced encoder's paging cadence (an Ogg page flushes at >4 KiB and >=4 packets, resynced from the writer's open-page state instead of drifting counters) and append caller PCM in bounded chunks after reserving every channel, latching the stream broken once a post-append emission fails.
- **Prevents:** Silent 192–384 MiB 8K whole-frame copies defeating streaming sinks (`cpu.rs` / `video_streaming.rs`).
- **Provenance:** `[CR]` PR #36 (`cpu.rs`), #104 (`cpu.rs`, `fc-png`), #106 (`fc-tiff`), #110 (`fc-jpeg-enc`), #123 (`fc-mp3`, `audio.rs`), #124 (`fc-vorbis`, `fc-ogg`); `[OCR]` `fc-tiff`, `fc-png`.

### `R-MEM-06`: Unconditional `ResourceBudget` caps & shared inner-codec thread budgets
- **Rule:** Never gate hard worker/pool caps on `prefer_performance_cores()`; keep mobile/heavy-codec caps off light desktop batches; check `max_scratch_bytes` before constructing filter state; derive inner `flacenc`/`rav1e`/`jixel` threads from outer batch budget; report effective executed workers.
- **Prevents:** 8×8=64 FLAC thread oversubscription, bypassed pool limits on non-P-core CPUs, and false `--threads 16` reports.
- **Provenance:** `[CR]` PR #6, #10, #13, #17, #44–#45, #57, #86 (`ffi/lib.rs`); `[OCR]` `cpu.rs`, `remux.rs`, `audio.rs` (2026-12-03/05 audits).

### `R-MEM-07`: No $O(N^2)$ loops, capacity-dropping clones, or `reserve`-vs-`len` bugs
- **Rule:** Ban `Vec::drain(..n)` front pops, per-item linear scans (keys/boxes/packets/selection/paths), full `ContainerPacket` clones for timestamps, and `vec![Vec::with_capacity(n); k]`. Compute `vec.reserve(target.saturating_sub(vec.len()))`, truncate reusable scratch planes on resolution shrink, and check queue capacity before inserting into `seen`. Index ids in a budgeted `HashMap`/`HashSet` before merging two lists instead of rescanning the merged list per entry. Keep byte and element/sample units explicit: never compare a byte remainder against a sample count, and convert once at the boundary. Ban dense `O(N^2)` transform matrices in hot DSP paths: an MDCT-class transform folds into an `O(N log N)` FFT with `O(N)` twiddles, never an `N x N/2` cosine table with `O(N^2)` dot products.
- **Prevents:** $O(N^2)$ MCP JSON key scans, stale trailing pixels on resolution shrink, capacity loss on planes `1..N`, and quadratic item/infe merges.
- **Provenance:** `[CR]` PR #6–#7, #10, #13, #15, #29, #33–#34, #37, #42, #52, #68, #96 (`fc-ogg`), #98 (`xtask/json.rs`), #112 (`fc-avif-parse`), #115 (`video_transcode.rs`), #124 (`fc-vorbis`); `[MS]` PR #83; `[OCR]` PR #52.

---

## 2. Checked Arithmetic, Concurrency, Cancellation & Progress (`R-CORE-01`..`R-CORE-04`)

### `R-CORE-01`: Wide checked arithmetic, `div_ceil`, `isize::MAX` & rational GCD
- **Rule:** Compute timescale/endpoint math in `u128` reduced via `gcd_u128` before `u32` narrowing; round spans in one step (never accumulate per-frame rounded µs); use `usize::div_ceil` + `<= isize::MAX`; compute checked `(rows - 1) * pitch + row_bytes` and cross-unit scaling (`ms * 1000`); use exact integer/rational boundaries in filters; reject non-finite floats.
- **Prevents:** NTSC 29.97/59.94 drift, AVI `u32` wrap, 32-bit `ceil_div` overflow, and `stz2` subtraction underflow.
- **Provenance:** `[CR]` PR #13, #15, #18, #33, #45, #48, #50, #52, #54, #97 (`domain/json.rs`), #108 (`fc-resize`); `[MS]` PR #76, #80; `[OCR]` PR #52 (`temporal.rs`, `filter_hook.rs`), `fc-tiff`, `fc-png`; `[Verifier]` `dep-zenavif-parse`.

### `R-CORE-02`: Safe scoped thread spawning, join guarantees & root-cause error precedence
- **Rule:** Use `thread::Builder::spawn_scoped` returning `WorkerStartFailed` (never `Scope::spawn`); drop senders and join already-started handles on partial spawn failure; wrap single-item fast paths in `catch_unwind`; drain `error_rx`/`result_rx` before mapping closed channels to `WorkerPanicked`; break and skip `flush()` after worker error; release windows/locks on panic.
- **Prevents:** `Scope::spawn` panics on thread exhaustion, detached handles, and `EncodeFailed` masked by `WorkerPanicked`.
- **Provenance:** `[CR]` PR #6–#7, #10, #14, #43, #56 (`video_streaming.rs`, `video_codecs.rs`); `[OCR]` PR #13, #56.

### `R-CORE-03`: Monotonic observer progress & cancellation propagation
- **Rule:** Report batch progress from a shared `AtomicU64` completed count (never claimed index or sequence); align `intra_total` units; cap pre-commit updates `< 100%` (UI `floor()`) and never return `Cancelled` post-commit; keep `NoopObserver` zero-overhead; synchronize cancel+claim and poll cancellation in every blocking decode/encode/drain/write-back loop.
- **Prevents:** Jumping to 100% before earlier workers finish, 20 s hang on cancel, and post-commit `Cancelled` failures.
- **Provenance:** `[CR]` PR #14, #43, #54, #57, #67–#68, #74, #84, #87, #99; `[MS]` PR #77; `[OCR]` 2026-12-03/05/09 progress/cancel audits.

### `R-CORE-04`: Non-destructive state transitions & error-latch integrity
- **Rule:** Validate lengths, headers, and buffers *before* `Option::take()` or setting one-shot `wrote_*` latches; never overwrite or clear permanent format/limit errors with transient source I/O errors or `"already consumed"`, while keeping retryable source `io::Error`s distinct and non-fatal. Never silently substitute a readable still primary for a sequence whose track/timing table failed to resolve: if a main track exists (or any track table fails to resolve), surface the malformed-table error instead of downgrading to a one-frame still, while a still with only non-main tracks (e.g. audio) stays a still.
- **Prevents:** Dropped frames on short output buffers, `fc-lzw`/`fc-jpeg-dec` masking root format failures, and an animation silently converting as its still cover image.
- **Provenance:** `[CR]` PR #84 (`WorkspaceDraftStore.kt`), #101 (`fc-lzw`), #106 (`fc-tiff`), #109 (`fc-jpeg-dec`), #112 (`fc-avif-parse`); `[Verifier]` `dep-gif-fc-gif`.

---

## 3. In-Tree `fc-*` Codecs, Bitstreams & Color/Alpha Fidelity (`R-CODEC-01`..`R-CODEC-05`)

### `R-CODEC-01`: Drop-in spec & external-oracle parity for every `fc-*` crate
- **Rule:** Cross-check every `fc-*` codec against external oracles (`ffmpeg`, `zlib`, `djpeg`, `libtiff`, `PIL`) on adversarial/legacy edge cases: `WhiteIsZero`, 9–15 bpp, empty DEFLATE distance trees, sym-16 zero repeats, `Repeat::Finite(0)`, `Plain Text` GCE reset, ancillary chunks between `IDAT`/`fcTL`/`fdAT`, `fcTL == IHDR`, unknown IFD types skipped, word-aligned IFDs, per-scanline PackBits, `WAVE_FORMAT_EXTENSIBLE` + `fact` + GUID/`cbSize`, RFC 3533 multiplexed Ogg + CRC/serial/BOS/EOS, and looped `read_exact`/`readFully` header reads. Never trust a mirrored oracle: an in-test decoder written with the same conventions as the encoder cannot prove conformance, so check encoder conventions against the spec text and an external decoder (`flac -t` also verifies the STREAMINFO PCM MD5) for LPC shift arithmetic (`>>`, never round-to-nearest), stereo decorrelation subframe order and bit depth (right/side is side-first at bps+1), Rice escape widths, and STREAMINFO bounds. When an oracle disagrees, verify the oracle's own coefficient/table data against the specification before changing the in-tree implementation (e.g. SMPTE 240M `Kr`/`Kb`; `yuv` 0.8.x swaps the red/blue luma weights).
- **Container-swap parity:** when replacing a container crate, diff the *bytes* it writes against the spec and an external reader, not only API names: EBML header element IDs (`0x42F2` max ID length = 4, `0x42F3` max size length = 8, `0x42F7` read version), Nero `chpl` (100 ns units, `u8` count, no duration), Matroska `DisplayUnit` values (0 pixels/1 cm/2 inches/3 DAR), `OpusHead` little-endian input rate vs big-endian `dOps`, `ES_ID`, `ReferenceBlock`-based BlockGroup keyframes, and `tx3g` sample framing. Prove it with an ffmpeg/ffprobe oracle on every container the pipeline writes (MP4, MKV, MOV, WebM) and re-run that parity after a long rebase, not just the in-tree roundtrip.
- **Prevents:** Passing toy roundtrips while failing real-world media silently.
- **Encoder API contracts:** a leaf encoder must reject (return 0 or a typed error), never truncate, when the output buffer cannot hold the whole packet, when the input exceeds the packet's declared frame length, or when the input format disagrees with the encoder; never ignore the caller's input `FormatDescription`. Emit the container's explicit channel-layout atom for >2 channels (`chan` for ALAC: size 24, `chan`, version 0, big-endian `CoreAudio` tag `(layout << 16) | channels`, two zero fields) and keep cookie constants (`max_run`, frame length) at the reference values.
- **Codec-swap output contracts:** when replacing a codec crate, diff its *output contract*, not only its API surface: interleaved channel order (WAVE/FFmpeg channel-mask order vs MPEG element order), SBR/PS or other extension reconstruction, priming/delay and error classes must match the old crate or the downgrade must be surfaced. A same-codec encoder→decoder roundtrip cannot catch a symmetric permutation; assert channel identity with distinct per-channel content, and enforce the spec frame cap (6144 bits/channel for AAC) by returning an error instead of emitting an over-budget packet whose container length field would silently truncate. Keep the replaced crate's bitrate-selection contract (snap non-table bitrates to the codec table) or reject symmetrically in `domain`; surface every deliberate downgrade (quality mode no longer VBR, missing gapless encoder-delay/padding metadata) in the crate docs and CLI help in the same change. Keep the encoder's error surface usable: `Display` for a wrapped I/O error names the cause, not just "sink failed".
- **Provenance:** `[CR]` PR #5, #9, #13, #17, #30–#31, #33–#34, #95–#96, #102–#107, #109–#110, #121, #123–#124; `[OCR]` `fc-*`, `FfmpegTools.kt`, `BenchmarkValidation.kt`, `fc-yuv` (PR #113), `fc-flac` (PR #118), `fc-alac` (PR #120), `dep-containr` (`fc-containr` mux/demux byte parity); `[Verifier]` `dep-prereq-lzw`, `dep-gif-fc-gif`, `dep-prereq-deflate`, `dep-tiff-f13`, `dep-zenavif-parse`, `dep-zune-jpeg`.

### `R-CODEC-02`: Exact bitstream syntax, emulation-prevention & static math verification
- **Rule:** Strip `0x00 0x00 0x03` RBSP before reading SPS/PPS/VPS fields; use MSB-first `esds` lengths; pad even RIFF/ANMF chunks; verify ISOBMFF offsets (`colr` plain box vs `FullBox`, `ftyp`/`mdat` `largesize`, `pitm` v0/v1 + `ipma` essential `0x80` and flag-bit-0 association width, `irot` before dimension match, `iloc` v1/v2); read `av1C` as marker+version byte 0 (`0x81`), profile/level byte 1, tier/depth/subsampling byte 2; reject truncated/unrepresentable configs instead of fabricating `1920x1080`/8-bit defaults; assert compile-time/unit identities on static tables & kernels (`INV_ZIGZAG[ZIGZAG[k]] == k`, linear-ramp reproduction, Mitchell-Netravali vs Keys, exact `f32` JSON). Mirror the reference decoder's arithmetic boundaries exactly: the zero-run sign toggle applies to the full 16-bit run (0xFFFF inclusive), and a size decision must use the real element header width (23 bits full, 55 bits partial), never an overstated header. Require `ID_END` before accepting a `raw_data_block` (byte-align padding only after it); parse `GASpecificConfig` (`frameLengthFlag`, `dependsOnCoreCoder`+delay, `extensionFlag`) for every LC configuration before branching on `channelConfiguration`; keep the signalled core rate for explicit-SBR ASCs (the first rate field is the core rate), read the extension rate and inner core object type before `GASpecificConfig`/PCE, reject reserved (13/14) or zero escape extension rates, and reject a non-LC core; and always code the LFE element with `ONLY_LONG_SEQUENCE` on its own long-only TDAC path, never with a frame-global transient sequence. A bitstream writer must also prove its own arithmetic: per-granule budgets sum to at most the frame payload, every value fits its length field (12-bit `part2_3_length`), optional padding (count1 quads) is bounded by that field rather than by the frame, and a test/debug assertion proves the packed payload never exceeds the fixed frame size. Mirror the reference decoder's spec tables exactly (`tan`-derived intensity ratios; LSF scalefactor ranges keyed on the intensity channel only, preflag independent of block type), share one derived geometry (mixed-block long subbands) across reorder/IMDCT/antialias, and apply the inverse of the decoder's alias butterfly on the encoder side. Pad a trailing partial classword to the classbook dimension (the decoder uses leading digits only), and size residue against the per-block `n/2 * channels` (the decoder clamps `residue_end`) rather than the long-block length.
- **Prevents:** Corrupted 17-entry `INV_ZIGZAG`, sign-flipped bicubic kernels, rotated HEIC thumbnail mismatches, misread `av1C` depth/level, truncated blocks accepted as complete, and 960-sample or LFE-short-window configs the decoder cannot honour.
- **Provenance:** `[CR]` PR #4–#5, #9, #13, #17, #33, #48–#49, #97, #105, #108–#109, #112, #120–#121, #123–#124; `[OCR]` PR #13, Animation Stage 1–3, `fc-jpeg-dec`, `fc-resize`, `fc-alac` (PR #120); `[Verifier]` `dep-zenavif-parse`.

### `R-CODEC-03`: Streaming writer poisoning & trailer finalization
- **Rule:** Poison streaming writers on any partial sink `write`/`flush` failure so retries/`Drop` never replay bytes or append bogus `IEND`/headers; commit sequence/BOS state only after `write_all` succeeds; latch first sink error (`Ok(0) -> WriteZero`); always call `finish()`/`finalize()` to verify CRC/`IEND`/EOS trailers; reject structural IFD tag overrides; hold trailing-dependent headers until `finish()`. Latch the stream broken after any post-progress emission failure, not only on sink write errors. Metadata tag finalization: frame counts exclude the tag frame while byte counts include it, a tag is patched only while it is still queued (never into an already-drained audio frame), and a tag advertises only the fields the frame can hold.
- **Prevents:** Silent `Drop` corruption in `fc-png`/`fc-ogg`/`fc-lzw` and unchecked corrupt `IEND`s in `fc-ico`.
- **Provenance:** `[CR]` PR #5, #17, #96 (`fc-ogg`), #101 (`fc-lzw`), #104 (`fc-png`), #107 (`fc-ico`), #123, #124 (`fc-vorbis`); `[OCR]` `fc-ico`, `fc-ogg`, `fc-png`, `fc-tiff`.

### `R-CODEC-04`: Native-precision alpha, unpremultiplication, inversion & independent color/range propagation
- **Rule:** Test opacity and unpremultiply at native bit depth before 8-bit truncation; verify CMYK/YCCK inversion, `ExtraSamples`, `FillOrder` on 2..=7-bit, sub-byte grayscale+`tRNS`, and 32-bpp ICO alpha vs AND mask with value-level roundtrips; propagate YUV matrix & full/limited range independently; reject unsupported RGB matrices only on RGB-converting paths (never YUV-to-YUV); format pad colors in destination pixel space and match RGB/RGBA strides.
- **Prevents:** `1022/1023` alpha rounding to opaque, `MAE ~128` CMYK inversion bugs, and RGB bytes written into `L8` pads.
- **Provenance:** `[CR]` PR #5, #9–#10, #17, #29, #35, #48, #54, #104, #106–#107, #110; `[OCR]` `fc-jpeg-enc`, `fc-tiff`, `fc-png`, `fc-ico`, Animation Stage 2.

### `R-CODEC-05`: Never silently drop metadata, subtitles, bit depth, or decode errors
- **Rule:** Fail on Symphonia `DecodeError`, premature EOF, or mid-stream rate/channel switches; preserve or explicitly reject 20/32-bit PCM, 64-bit float, BE float in MKV, attachments, chapters, tags, `tx3g`/subtitles (note: `containr` `tx3g` ↔ `S_TEXT/UTF8` conversion is valid), and FLAC metadata blocks.
- **Prevents:** Silent audio truncation and writing `F32Be` samples under LE Matroska tags.
- **Provenance:** `[CR]` PR #6–#7, #10–#11, #13–#14, #30–#33, #60, #104; `[OCR]` `video_anim.rs` (`fc-png`).

---

## 4. Media Containers, Muxers, Timelines & Audio/Filter Parity (`R-MEDIA-01`..`R-MEDIA-05`)

### `R-MEDIA-01`: Unified visible-timeline origin, signed preroll & single-shift rebasing
- **Rule:** Keep decode preroll/reference frames in decoder feed, exclude from visible `TrackPresentation` and movie origin; compute shared origin from surviving tracks' visible presentation start only; preserve signed negative preroll PTS across HW decoders; never apply `rebase_source_packets` to 0-based temporal filter outputs; avoid double-trimming Opus `pre_skip` or `DiscardPadding`; exclude frames at/after exclusive `clip_end_us` without `remaining.max(1)` ghost frames.
- **Prevents:** Dropped B-frames before `elst` start, double origin shifts in NVENC/temporal paths, and 1 µs ghost frames.
- **Provenance:** `[CR]` PR #7, #13, #15, #17, #41–#42, #49, #52–#54, #76, #84, #87; `[MS]` PR #76; `[OCR]` PR #13, #52.

### `R-MEDIA-02`: Multi-track sync, container clocks & PCM contiguity
- **Rule:** Retime or explicitly reject *all* surviving audio, external-audio (including `Replace`), and timed-text tracks on video speed/VFR-conform changes; preserve or reject PCM timing gaps/overlaps; reassemble multi-packet TS PAT/PMT, unwrap 33-bit clocks continuously, never init PID clocks from unstamped PES, interleave all tracks by DTS before `<= 100 ms` PCRs, keep CC unchanged on PCR-only packets; infer durations in presentation order; map chunk IDs by original stream ordinal. Select auxiliary tracks by their declared auxiliary type (exact alpha URN from `auxi`/`auxC`), never by handler alone or a raw byte scan, and never let an untyped or conflictingly linked aux track shadow the alpha track.
- **Prevents:** 26.5 h TS rollover glitches, desynced subtitles/replaced audio, dropped 990 ms AVI PCM gaps, and alpha paired with a depth/other aux track.
- **Provenance:** `[CR]` PR #13, #15, #33, #42, #52–#53, #112; `[OCR]` PR #13 (`avi.rs`, `mpegts.rs`), PR #76 (`ffi/lib.rs`).

### `R-MEDIA-03`: Speaker-layout remixing & resampler delay/tail discipline
- **Rule:** Remap/fold *all* source channels by validated speaker mask/layout (never channel count alone or truncating channels `>= target`); flush Rubato with zero-padding guarded by `available > 0`, skip `output_delay()`, cap drained frames to remaining `expected`, reject `EmptyOutput` before opening writers, and split upsampled chunks to codec frame caps (`VORBIS_CHUNK_FRAMES`). For an in-tree resampler, prove chunk-boundary independence bit-exactly: the window is zero outside kernel support, *interpolated* table weights are zeroed outside the true support too, the edge normalizer sums exactly the taps actually applied, and history pruning never drops a tap inside support (a ceil-rounded tap grid reaches past `floor(x - radius)`). Bound the drain loop with the engine's own tail bound and verify the emitted frame count against the exact target before reporting success.
- **Prevents:** Dropped LFE/center channels, 560-frame startup delay shift, `src[n..n]` flush panics, output that changes with the caller's chunk size at the stream edges, and a silently shortened audio track muxed under a full-length video.
- **Provenance:** `[CR]` PR #6–#7, #10–#11, #14, #26–#27, #31, #34; `[OCR]` PR #53–#54 (`audio_speed.rs`, `video_transcode.rs`), #115 (`fc-resample`).

### `R-MEDIA-04`: Domain-to-execution & path-vs-FD filter parity
- **Rule:** Validate filters on *post-filter* geometry and *surviving, supported* streams; normalize `1.0x` speed before chain validation and build chains from already-normalized state; reject filters on `vcodec=copy`/`acodec=none`/video-only/skipped codecs; keep path and FD stage order + `sizing_trim()` identical; never activate float-clamping `AudioFilterAdapter` for FPS-only video resamples; preserve `i32`/`Int24` precision and even 4:2:0 crop/scale/pad alignment.
- **Prevents:** Rejecting valid `--scale`/`--crop` ICO stacks pre-filter, `scale->pad` shearing, and silent filter no-ops.
- **Provenance:** `[CR]` PR #41, #43, #50–#54, #59, #65, #76; `[OCR]` PR #52, #76, FFI Parity Integrator (`fd.rs`).

### `R-MEDIA-05`: Symmetric geometry, codec & container bounds across `probe`/`domain`/`pipeline`
- **Rule:** Share one constant/validator across `probe`, `domain`, and `pipeline` for max dimensions, pixel caps, packet caps, AVI `u32` µs duration, and MP3/AAC/ALAC/Opus rate-channel bounds so admitted inputs never fail late and emitted outputs always reopen. Check every dimension source independently (still primary *and* main track) against the same cap, and resolve `iloc` construction methods per spec: 0 = file-relative (EOF bound), 1 = `meta/idat`-relative (bound extents and implicit lengths by `idat.end`), 2 = item-relative (reject as unsupported unless implemented).
- **Prevents:** Admitting `131073×128` or 8 kHz AAC files only to fail after full decode, emitting unreadable MJPEG/QOI outputs, or returning container bytes from the wrong `iloc` source.
- **Provenance:** `[CR]` PR #5, #26–#28, #32, #35, #42, #45, #76, #106–#107, #109, #112.

---

## 5. Probe Boundary, Security & Atomic Staging I/O (`R-IO-01`..`R-IO-04`)

### `R-IO-01`: Strict single-boundary validation & zero reopening
- **Rule:** Parse CLI flags, bitrates, container headers, and codec eligibility ONCE in `crates/probe`—share `fc-*` header/layout/trailer validators so `probe` and `pipeline` never disagree, and wire new decoder magic (e.g. BigTIFF `II+\0`/`MM\0+`) into `sniff_magic_format`. Never reopen a validated path or FD diagnostic label in `pipeline` or fallbacks; verify header fingerprint if consuming cached probe offsets; separate bounded header scans from 512 MiB reads and propagate `ProbeError::Io` during directory walks.
- **Prevents:** TOCTOU BMP/HEIC swap mismatches, dead BigTIFF code, and unreadable-file `Io` errors swallowed as skips.
- **Provenance:** `[CR]` PR #5, #7, #10–#11, #13–#14, #17–#18, #26–#31, #33–#35, #38, #40, #42, #44–#45, #48, #60, #106–#107, #109; `[OCR]` PR #13, #76, `fc-*`.

### `R-IO-02`: Complete no-clobber alias, hardlink, traversal & non-regular target protection
- **Rule:** Compare canonical paths + `(dev, ino)` for existing targets across *every* generated filename (`frame_NNNNNN.ext`) and *every* batch item; reject `Component::ParentDir` (`..`) in unresolved suffixes and sanitize `.`/`..` stems; reject non-regular FIFOs/sockets (`!metadata.is_file()`).
- **Prevents:** Hardlink/symlink clobbering, `...gif` parent-dir traversal (`CWE-22`), and hanging on named pipes.
- **Provenance:** `[CR]` PR #6–#7, #43–#45, #59, #66, #69, #76; `[OCR]` 2026-11-28 Probe fix.

### `R-IO-03`: Exclusive atomic staging with armed rollback & permission preservation everywhere
- **Rule:** Stage outputs in `crates/`, `xtask/`, and tests via `create_new(true)` + `#[cfg(unix)] .mode(0o600)` (`0o700` dirs) + short PID/nonce names independent of destination basename length; preserve existing target permissions on commit; keep cleanup armed through `fs::rename` failure; unlink only invocation-owned files; enforce cache/output quotas *during* extraction.
- **Prevents:** `NAME_MAX` staging failures, symlink races (`CWE-59`), `0600 -> 0644` widening (`CWE-276`), and `xtask` `.tmp-<pid>` collisions.
- **Provenance:** `[CR]` PR #4–#7, #9, #38, #43, #60, #77, #82, #92; `[MS]` PR #77; `[OCR]` `verify-gui`, `dep-tempfile`, PR #13.

### `R-IO-04`: Validate everything BEFORE `create_dir_all` or FD output truncation
- **Rule:** Complete all mode, codec, mux, edit, and non-empty-output checks before creating output directories or calling `prepare_output` on caller-owned Android SAF FDs; never swallow `probe_*` errors with `.ok()`.
- **Prevents:** Truncating user SAF documents before rejecting incompatible tracks/filters, and orphaned empty directories.
- **Provenance:** `[CR]` PR #33, #45, #60 (`fd.rs`), #76 (`fd.rs`); `[OCR]` PR #76 (`ffi/lib.rs`).

---

## 6. GPU, FFI, Unsafe & Platform Portability (`R-GPU-01`..`R-GPU-05`)

### `R-GPU-01`: CUDA / NVDEC / NVENC synchronization, drop order & quarantine lifecycles
- **Rule:** Declare CUDA streams/contexts *before* NVENC sessions so drop order drains EOS first; keep pitch/stride identical across alloc/register/pack and unmap before overwrite; unregister on map failure; synchronize CUDA copies/events *before* unmapping frames (including error paths); use blocking `doNotWait=0` only on ready slots, `while`-drain when duplication exceeds ring slots, and no duplicate EOS in `Drop`; quarantine session+buffers+streams together on unconfirmed abort; query per-codec GPU caps; split Annex-B PES into single AUs; keep assertions out of `extern "C"` callbacks; zero raw/pinned memory via `*mut u8` before `&mut [u8]`; gate `/dev/dri` probing on `nvenc_compiled`.
- **Prevents:** Stream UAF on abort, unmapped CUDA writes, 2048 pitch mismatches, Pascal HEVC B-frame failures, and UB slices.
- **Provenance:** `[CR]` PR #14–#15, #18, #37, #45, #52, #57; `[OCR]` PR #18, #37, #52, #76, Spatial/Temporal audits.

### `R-GPU-02`: Android MediaCodec NDK ABI, HW-only filtering & EOS drain order
- **Rule:** Match exact NDK C signatures (never check `void` `AMediaFormat_set*` as `bool`); treat `AMediaCodec_getOutputBuffer` as offset-adjusted and verify plane strides + `slice_height`; pass seconds to `KEY_I_FRAME_INTERVAL`; require `api_level >= 28` for encode; parse `media_codecs.xml` structurally following `<Include href=.../>` and reject SW prefixes (`OMX.google.`, `c2.android.`, `android.`); drain decoder EOS with `size > 0` payload before signaling encoder EOS; verify coded VCL/OBU picture before counting unflagged buffers as frames; verify rendered-vs-encoded frame count on Surface pipelines.
- **Prevents:** `void`-to-`bool` UB, double-applied buffer offsets, 60 s GOP intervals, and silent frame drops.
- **Provenance:** `[CR]` PR #61, #76, #84, #87; `[OCR]` MediaCodec NDK & Stage 1 audits.

### `R-GPU-03`: Dynamic-loader & platform portability
- **Rule:** Verify OS/ABI-specific `RTLD_*` constants (Android LP32 `RTLD_NOW=0`/`RTLD_GLOBAL=2`; all Apple Darwin targets for `RTLD_LOCAL=4`); cast `dlsym` pointers as function pointer values (never `ptr.as_ref()` deref); keep `Library::new` `pub(crate)` system-soname-scoped; gate Unix APIs behind `#[cfg(unix)]` and `compiled_capabilities()` behind exact `target_os`; require `reason = "..."` on every `#[allow(unsafe_code)]` (including tests) and document every `unsafe` file/feature scope in `AGENTS.md`; verify sysfs/ARM CPUID probing and reject unreachable enum variants.
- **Prevents:** `strlen` machine-code deref segfaults, Android LP32 `RTLD_GLOBAL` flags, and Windows build breaks.
- **Provenance:** `[CR]` PR #10, #18, #22–#23, #55, #61, #76, #100; `[OCR]` `dep-libloading`; `[Verifier]` `dep-libloading` (`dynlib.rs:76`).

### `R-GPU-04`: FFI boundary truthfulness & error/path sanitization
- **Rule:** Never leak raw Cargo rebuild hints or `/data/user/.../fastconv-staging` paths across FFI; preserve probed audio/video codec metadata in `FfiMediaInfo`; match CLI and FFI option semantics identically; reject contradictory `HardwareCapabilities` pairs; never report `Cpu` when `MediaCodec` ran.
- **Prevents:** Internal sandbox paths in UI banners, runtime `FeatureDisabled` surprises, and `vcodec="copy"` re-encoding.
- **Provenance:** `[CR]` PR #61, #84, #86–#87; `[OCR]` Android Stage 0–2 audits, `capabilities.rs`.

### `R-GPU-05`: ARM64 JNA/`libffi` GP-argument budget at the UniFFI boundary
- **Rule:** Count the *machine-level* arguments of every exported UniFFI function, not the Rust parameter count. Each record, data-carrying enum, `Option`, `String`, `Vec` or callback lowers to at least one GP register (a `RustBuffer` is a 24-byte by-value struct passed indirectly), and ARM64 `AAPCS64` provides only 8. Bundle related parameters into one `#[derive(uniffi::Record)]` request record when a signature approaches or exceeds that budget, keeping only the observer/callback separate, and re-count after adding parameters or bumping UniFFI/JNA. Device-verify any exported signature that stays a large flat argument list.
- **Prevents:** `libffi` on ARM64 undercounting spilled stack slots, which corrupts trailing arguments and SIGSEGVs on device (HOTFIX-46 `transcode_video`).
- **Provenance:** `[OCR]` PR #114 (HOTFIX-46); on-device repro + verification on a Pixel 9a via a SCHWARZ savant dispatch.

---

## 7. CLI, FX-CLI & Help/Doc Parity (`R-CLI-01`..`R-CLI-02`)

### `R-CLI-01`: Exact `--help`, error label & feature-flag parity
- **Rule:** Verify every `--features <feat>` mentioned in help/errors is forwarded in that crate's `Cargo.toml`; never mention FX-only flags (`--trim`/`--speed`/`--fps`) in `fastconv` help; document `--hwdecode cpu` for all Surface-incompatible filters; never mislabel audio/decoder failures as `"image"`/`"encoder"`; keep decimal `MB` vs binary `MiB/s` units and mixed-batch summaries truthful; state actual batch defaults & per-codec limits.
- **Prevents:** Advertising unforwarded `--features mediacodec`, mislabeled `"failed to encode image"` Opus errors, and mixed units.
- **Provenance:** `[CR]` PR #6–#7, #13, #18, #20, #30, #32, #84, #87; `[OCR]` CLI/FX audits.

### `R-CLI-02`: Smart routing & error classification consistency
- **Rule:** Align single-file vs directory sniffing (`--to apng`, audio-only `isom` MP4s, poster stills beside videos, incomplete animation scans); map invalid flag/format combos to `InvalidArgument` (not `Unsupported`); trim `--to` and inferred extensions identically; match UniFFI Kotlin names & host NDK cross-build docs.
- **Prevents:** `clip.png` colliding with `clip.mp4` in directory mode and `--to apng` falling back to static PNG.
- **Provenance:** `[CR]` PR #45, #48, #58, #60, #76 (`docs/android-ffi.md`).

---

## 8. Linux COSMIC GUI (`R-COSMIC-01`..`R-COSMIC-03`)

### `R-COSMIC-01`: Non-blocking intake, sequence ordering & atomic run snapshots
- **Rule:** Never run directory scans on the iced UI thread; commit async scans in sequence order (disable Start while scanning); snapshot options, FX, backend & output dir at Start keyed to row occurrence IDs; lock mutations in BOTH `view` and `update` per workspace without blocking read-only/idle tabs; derive terminal state solely from typed `JobOutcome`; tag `StatusNotice` with workspace+cause; scope `OpenOutputFolder` to the current batch.
- **Prevents:** Out-of-order queue truncation, mid-batch option mutations, and cross-tab error banner clearing.
- **Provenance:** `[CR]` PR #59, #65–#66, #68–#69, #73; `[MS]` PR #83; `[OCR]` COSMIC Stage 0–1.

### `R-COSMIC-02`: Single-source capability gating, scope isolation & clean copy
- **Rule:** Drive control visibility, live validation, `can_start`, `convert_start_blocker`, `launch_candidates`, and `Remove/Delete` from the exact same predicates on visible/filtered rows; isolate standalone-audio vs video-audio-extraction drafts; clear incompatible dependent options on mode/format switch; never leak raw CLI flags or Rust `ParseIntError` in UI copy; map validation borders per-field; cap progress `< 100%` when jobs skipped/failed and guard `.max(prev)` across indeterminate transitions.
- **Prevents:** Deleting filter-hidden rows, offering QSV/NVENC-on-GIF, and progress bars hitting 100% with skipped rows.
- **Provenance:** `[CR]` PR #59, #65–#66, #68–#69; `[MS]` PR #83; `[OCR]` COSMIC Stage 0–2 & Progress audits.

### `R-COSMIC-03`: Responsive layout geometry, drag baselines & packaging
- **Rule:** Rebase column drags on fitted displayed widths & pre-press hover cursor; keep header/Start/drawers usable at `920×620` (no fixed 300 px menus on 2-item pickers); wrap truncated cells in unconditional tooltips; keep raw `PathBuf`s; match Wayland app ID and absolute escaped `Exec` in desktop entries.
- **Prevents:** Jumping column drags, crushed headers at min window size, and `PATH`-dependent desktop launches.
- **Provenance:** `[CR]` PR #59, #63, #66, #68–#69; `[OCR]` COSMIC Stage 0–2.

---

## 9. Android GUI, Compose & SAF/Kotlin Bridge (`R-ANDROID-01`..`R-ANDROID-07`)

### `R-ANDROID-01`: SAF identity, returned `DocumentFile` handles & safe overwrite/MediaStore routing
- **Rule:** Compare `DocumentsContract` authority + document ID (never raw URI strings); distinguish tree-only vs `/tree/.../document/...` via `SafRoutingPolicy`; operate on returned `DocumentFile` handles (never `findFile` post-create or `ContentResolver.delete` on tree children); stage `OVERWRITE` via unique nonce temp inside one rollback guard checking every boolean return; route MediaStore inserts by *output* MIME type, match `DISPLAY_NAME` case-insensitively with `Locale.ROOT`, preserve extensions across truncation & IPC, and stage non-seekable pipes with bounded copy.
- **Prevents:** Tree/document alias data loss, `UnsupportedOperationException` on tree rollback, and Turkish-locale case bugs.
- **Provenance:** `[CR]` PR #77, #81, #84; `[MS]` PR #77; `[OCR]` Android Settings/Convert/Scaffold audits.

### `R-ANDROID-02`: Main-thread & persistable-grant safety
- **Rule:** Never call `ContentResolver.query`, `getType`, `File.exists()`, `releasePersistableUriPermission`, or `deviceResourceBudget()` on main; catch `UnsupportedOperationException` on SAF queries; release persistable grants on `Dispatchers.IO` ONLY *after* DataStore commit while keeping `READ` for referenced History entries; run pickers/DataStore in retained/app scopes (never disposable `rememberCoroutineScope`).
- **Prevents:** Main-thread ANRs, lost picker results on rotation, and broken History Open/Share grants.
- **Provenance:** `[CR]` PR #79, #84; `[OCR]` Android Settings/UI/Benchmark audits.

### `R-ANDROID-03`: Foreground Service, process-wide serialization, lossless Intent IPC & cancellation
- **Rule:** Run *all* long conversions/Frames/Stack in `ConversionForegroundService` with Android 15 `onTimeout`, atomic `lifecycleLock` admission, `startForeground()` before `stopSelf()`, and terminal `Failed` emission on reject; serialize native conversions behind a process-wide `companion object` `Mutex` excluding `probeMedia`; keep `ConversionRequestCodec` 100% lossless and fail-closed on corrupt extras; guard `.toDoubleOrNull()` with `isFinite()`; propagate cancellation through `onCleared()`, `Mutex`, and `invokeOnCompletion`. Rethrow a native `FastconvFailure.Cancelled` as `CancellationException` in every runner/validator catch chain (never record it as a failed row), and publish each format of a multi-format export independently so one failed write never withholds an already saved report.
- **Prevents:** Dropped `sizeBytes` hanging `awaitTerminal`, concurrent workspace OOMs, `"NaN"` `Slider` crashes, cancellations surfacing as FAIL rows, and a saved report becoming inaccessible because a second export failed.
- **Provenance:** `[CR]` PR #77, #79–#81, #84, #93, #116; `[MS]` PR #77, #80; `[OCR]` Android Settings/Frames/Convert audits.

### `R-ANDROID-04`: Kotlin/Rust capability, unit & draft-restoration parity
- **Rule:** Derive defaults, selectable codecs, and preflight from `FfiCompiledCapabilities` (`Stack` MediaCodec exclusion is intentional); keep UI validation and `ConversionRequestFactory` on one resolver (`vbitrate = kbps * 1000`, `'0'..'9'`, `1e-6`, Rust codec IDs, `hwdecode="cpu"` for spatial+temporal FX); validate only `QUEUED` jobs of matching family; never fabricate defaults on no-op Apply or overwrite user edits during async DataStore restore; never store unbounded lists in `SavedStateHandle`; handle DataStore `IOException` with `ReplaceFileCorruptionHandler` and buffered alerts, rethrowing `CancellationException`.
- **Prevents:** 1000× too-low video bitrates, DataStore races clobbering edits, and `TransactionTooLargeException` crashes.
- **Provenance:** `[CR]` PR #79–#80, #84, #86–#88; `[MS]` PR #80, #86; `[OCR]` Android Stage 0/2/Frames/Stack/Settings audits.

### `R-ANDROID-05`: Compose insets, themes, accessibility & truthful state
- **Rule:** Never early-return before `remember*`; style light/night/v27 splash themes and sync system-bar icon luminance; avoid double `statusBarsPadding()`; apply `navigationBarsPadding().imePadding()` around scrollable sheets; use `FlowRow` + `48.dp` min touch targets + `weight(..., fill = false)` pills; key progress animations on `(fraction == null, still)` and never wiggle when not `RUNNING`; never mark skipped/failed checks `passed = true` or leave test fakes in `src/main`; localize strings/`<plurals>` with `Locale.ROOT`; exclude desktop NVENC rows on Android. In debug benchmark UIs, report a median/ratio only from the complete median-of-N repeat set (partial samples render `n/a`), keep the concrete reason for every failed decode-back or stored-reference load instead of a generic string, never overwrite an already-recorded fixture failure, name asset-pinning tests for what they actually pin, generate fixtures so they meet the validation contract the rows assert (e.g. the expected channel count), and attach a live binary's path/version only to rows where that binary actually ran. When a row validates a probed container, a probe FAILURE is a failed check, never a silently omitted one (an unreadable container with no error may skip the check; an error may not), and a per-side duration expectation must carry its measured reason (ffmpeg CFR vsync requantizes `setpts=PTS/2` onto the fixture frame grid, so the ffmpeg side legitimately keeps 1500 ms while fastconv halves to 750 ms) and be pinned by a host test that actually distinguishes the two sides.
- **Prevents:** Black cold-start flashes, crushed action buttons at 2.0× font scale, misleading `PASS` rows, a correctly extracted file failing its own channel check, a one-sample time presented as a row's median-of-3 result, and JSON naming a binary that never executed.
- **Provenance:** `[CR]` PR #78–#79, #81, #90, #92–#93, #119; `[OCR]` Android Stage 0–3 & Benchmark audits, one-click benchmark suite audit.

### `R-ANDROID-06`: Android SDK ≥29 W^X packaging, ABI filtering & binary trust boundaries
- **Rule:** Never `execve` binaries from `filesDir` on SDK ≥29—ship debug executables in `jniLibs/<abi>/lib*.so` with debug `extractNativeLibs="true"`; match `abiFilters` to built `.so` ABIs and prune stale ABIs; catch both `UnsatisfiedLinkError` and follow-on `NoClassDefFoundError`; never passively probe/execute untrusted SAF/app-data binaries without explicit Run action and version/identity binding (this includes a picker path restored from persistence, and the accepted binary's digest identity must be re-verified through execution so a replacement between probe and run is refused); put debug-only unit tests in `src/testDebug`, never `src/test`. An auxiliary binary executed beside the accepted one (ffprobe) carries its own captured identity re-verified before every execution, never only the primary binary's. When a build step stages executables into a jniLibs source dir via an Exec task, order that task before EVERY consuming merge task (`mergeDebugJniLibFolders` *and* `mergeDebugNativeLibs`): sibling `dependsOn` edges are unordered, so depending only on the native-libs merge can package the folder merge's output before the binaries exist. Assert the staged artifact in the produced APK (unzip listing), not just in the build log.
- **Prevents:** SELinux/W^X `execve` failures, ARM64-vs-x86_64 APK crashes, silent execution of a planted or swapped binary, a debug APK silently shipping without its bundled binary, and broken `testReleaseUnitTest`.
- **Provenance:** `[CR]` PR #77, #92–#93, #119; `[OCR]` Android Benchmark/Scaffold audits, PR #122 (bundled debug ffmpeg staging task ordering + ffprobe identity); `[Verifier]` `android-tab-titles-8`.

---

### `R-ANDROID-07`: Diagnostics & crash-report exports (bounded, path-free, honest limits)
- **Rule:** Bound a diagnostic breadcrumb/export store on both write *and* read (ring capacity + byte budget, and cap the bytes read back so a corrupt newline-free line is never materialized), persist it atomically (unique temp in the same directory + rename, cleanup on failure) and keep all disk/binder work off the main thread (the main thread may touch only the in-memory ring). Never put content URIs, percent-encoded document IDs, display names, file contents or staging paths into a breadcrumb or exported report - export the failure class, not arbitrary user-facing error text (it can retain bare file names), and record a picked folder as a boolean rather than its URI/name. Publish a derived count inside the same critical section as its mutation, capture the persisted snapshot under that same lock, and record terminal events from the state-publication callback rather than a conflating flow collector, exactly once per job (ignore duplicate terminal reports for the same job). Derive exit reasons from the platform's historical exit records (API 30+) as pure JVM logic with fakes in unit tests, show an abnormal-exit banner once per exit, gate exports on an explicit ready state, and state the report's honest limits (no logcat, tombstones or native signal handler).
- **Prevents:** User-path leakage in shared crash reports, OOM from a corrupt persisted log, stale counters and lost terminal events, main-thread ANRs in diagnostics code, and fabricated crash evidence.
- **Provenance:** `[OCR]` Android crash-report audit, PR #117; `[CR]` PR #117, #119.

---

## 10. `xtask`, Benchmarks, Tests, CI & Manifests (`R-BUILD-01`..`R-BUILD-05`)

### `R-BUILD-01`: Workspace lints, excluded-workspace lockfiles & routing-table sync
- **Rule:** Every crate—including `crates/pipeline`, `crates/ffi`, and `apps/linux-cosmic`—must enforce workspace lints; regenerate `apps/linux-cosmic/Cargo.lock` + commit `Cargo.lock` on every shared-crate dep change; update `AGENTS.md` crate routing & `fastconv-rules.json` when adding `fc-*` crates; never leave empty no-op public Cargo feature flags; keep Android CI path filters inclusive of all `ffi` workspace deps.
- **Prevents:** Silent lint bypasses in FFI/pipeline, `--locked` COSMIC build failures, and stale OCR boundary warnings.
- **Provenance:** `[CR]` PR #4, #6, #9, #22, #97, #100, #103–#104, #107–#110; `[OCR]` `dep-*`, Android audits; `[Verifier]` `dep-gif`, `dep-yuv`.

### `R-BUILD-02`: Non-vacuous, feature-gated, RAII-cleaned tests
- **Rule:** Use `Drop` `TempDir` guards; assert exact error variants/flag diagnostics, non-default overrides, asymmetric/full-resolution pixels, and real container layouts (never `.is_err()`, `ok || err`, `synthetic_png` IDAT-only APNG, or `inSampleSize=2` lossless checks); gate tests on the exact union of encoder+decoder features + usable GPU; use `runCurrent()` for `backgroundScope` coroutine tests; never call `std::process::abort()` in unit tests; keep tests independent of `CARGO_TARGET_DIR` and host `/tmp`. Synthetic wire fixtures must be independent literal records (or a helper with its own documented layout), never generated by a helper that mirrors the parser under test.
- **Prevents:** Vacuous tests passing on dead code, missing feature-gate compile breaks, leaked temp dirs, and a fixture helper that hides a bit-layout defect by sharing it with the parser.
- **Provenance:** `[CR]` PR #4–#7, #9, #11, #13–#17, #26, #29–#30, #32, #34, #36, #42–#43, #45, #48, #51–#52, #56, #58, #60, #65, #67, #79, #82, #92, #102, #104, #106, #108–#109, #112; `[OCR]` PR #52, Android audits.

### `R-BUILD-03`: Cargo artifact resolution, subprocess supervision & script safety
- **Rule:** Resolve binaries via `cargo --message-format=json` parsed with a JSON parser (never hardcoded `target/release`); supervise subprocesses in process groups with deadlines, concurrent stderr draining, and separate EOF-vs-truncation flags; remove stale screenshots/`uiautomator` dumps before capture; match crash logs by PID/package; never rewrite `gradlew` in-place; assign shell `$(...)` to variables under `set -e`; set `persist-credentials: false` on `actions/checkout` and pass `--locked` in verify/release scripts. A build-cache stamp or marker embeds every input that changes the artifact (dependency pins/hashes, API level, recipe counters), not only the upstream version and the output hash, and a cache hit re-checks all of them before skipping a rebuild. A cached GPG keyring never proves signer identity: bind every signature verification to the pinned primary-key fingerprint (VALIDSIG's primary field) on every run. An `--offline` mode fails on a cache miss instead of downloading, and every staged artifact is replaced atomically with stale siblings removed first (a leftover file must never be hashed into a new stamp as current). Under `pipefail`, a no-match `grep` in a command substitution aborts before the intended diagnostic: capture with `|| true` and keep the explicit error. Dedup user-supplied target lists in every branch, and clean fixed-name temp files on the `--clean` path.
- **Prevents:** Benchmarking stale binaries, truncated logs certifying "no ANR", `gradlew` inode corruption, silently reusing objects built from old deps/API levels, accepting a signature from a non-pinned key, network access during an "offline" build, and a stale sibling binary recorded as freshly built.
- **Provenance:** `[CR]` PR #4, #55, #68, #77, #81–#82, #93; `[MS]` PR #82; `[OCR]` `verify-gui`, `gradlew` audits, PR #122 (offline guard, VALIDSIG binding, deps identity, ffprobe stamp lifecycle, pipefail listing, ABI dedup).

### `R-BUILD-04`: Honest benchmark harnesses & full SPDX parsing
- **Rule:** Preflight `ffmpeg -encoders` flags (`V.....`, not `-h`), validate every timed repetition before overwrite with `-xerror` + pixel/PCM checks, never generate audio fixtures with `ffmpeg`, never attribute fastconv PSNR/SNR to unmeasured `ffmpeg`, format lossless PSNR as `exact`/`n/a` (never `0.00 dB`), and never synthesize cross-snapshot ratios; validate licenses with a full parenthesized SPDX parser + operative license text. Choose a lossy-audio alignment lag on the same signal you score: a short prefix window is lag-ambiguous for stationary test tones (half-period offsets score nearly as well), so re-score the top candidate lags on the full signal (or use a phase-robust metric) instead of loosening the SNR bar. A pre-existing harness failure that blocks a codec swap is documented and deferred explicitly, never silently ignored.
- **Prevents:** `(MIT OR Apache-2.0) AND GPL-2.0-only` license bypasses, unverified benchmark claims, and a mis-aligned tone failing every encoder while the real signal is fine.
- **Provenance:** `[CR]` PR #4–#7, #9, #15, #42, #45–#46, #53, #56, #62, #67, #75; `[OCR]` Android Benchmark audits; PR #121 (prefix-window lag heuristic).

### `R-BUILD-05`: Cross-crate / multi-workspace propagation & review hygiene
- **Rule:** When fixing a shared invariant or UI guard, sweep all sibling workspaces (`Convert`/`Frames`/`Stack`) and sibling crates in one commit; run target/feature-gated `clippy` (`--target aarch64-linux-android --features all-codecs,mediacodec`, `--features nvenc`) and `cargo fmt --all -- --check`; repeat `cargo fmt --check` and `cargo clippy` inside every workspace-excluded member (`crates/ffi`, `apps/linux-cosmic`), because root `cargo xtask verify` only covers the main workspace; commit local changes before `$open-code-review current branch` and push fix commits *before* resolving review threads; verify clean committed SHA before `STATE.md` benchmarks.
- **Prevents:** Partial fixes leaving `Frames`/`Stack` broken, ungated formatting/lints in excluded workspaces, stale-HEAD re-reviews, and `BENCHMARK_DRIFT`.
- **Provenance:** `[CR]` PR #7, #10, #18, #30, #80, #84, #87, #109; `[MS]` PR #83; `[OCR]` Babysit/OCR audits, PR #114; `[Verifier]` `dep-gif-fc-gif`.

---

## 11. Review-to-Rule Capture (`R-PROC-01`)

### `R-PROC-01`: Every confirmed `$babysit` issue becomes a durable rule
- **Rule:** Whenever an issue is confirmed at any stage of `$babysit` (self-review/OCR, CodeRabbit, CI, merge conflict, or a post-merge regression), fold it back into this file before handback: extend the matching `R-*` section with the failure mode and its concrete prevention, or add a new rule/section when none fits, and update the Quick Lookup table if the rule covers a new path or subsystem. Cite the PR in its **Provenance** line. Only genuinely non-generalizable style nits may be left out, and then they are listed as deliberately ignored in the PR report with a one-sentence reason.
- **Prevents:** The same defect being re-litigated in every later PR because a reviewer caught it once but the lesson lived only in a closed thread.
- **Provenance:** Operator directive (2026-12-20) after PR #112; complements `R-BUILD-05` review hygiene.
