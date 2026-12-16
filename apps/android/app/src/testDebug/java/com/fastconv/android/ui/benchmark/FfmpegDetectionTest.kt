package com.fastconv.android.ui.benchmark

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FfmpegDetectionTest {

    private val deviceAbis = listOf("arm64-v8a", "armeabi-v7a")

    private fun elfHeader(machine: Int, magic: Boolean = true): ByteArray {
        val header = ByteArray(ElfAbi.MIN_HEADER_BYTES)
        if (magic) {
            header[0] = 0x7F
            header[1] = 'E'.code.toByte()
            header[2] = 'L'.code.toByte()
            header[3] = 'F'.code.toByte()
        }
        header[ElfAbi.EI_DATA_OFFSET] = ElfAbi.ELF_DATA_LITTLE_ENDIAN.toByte()
        header[ElfAbi.E_MACHINE_OFFSET] = (machine and 0xFF).toByte()
        header[ElfAbi.E_MACHINE_OFFSET + 1] = ((machine shr 8) and 0xFF).toByte()
        return header
    }

    @Test
    fun elfMachineMapsTheFourAndroidAbis() {
        assertEquals(ElfAbiResult.Known("arm64-v8a", 0xB7), ElfAbi.parse(elfHeader(0xB7)))
        assertEquals(ElfAbiResult.Known("x86_64", 0x3E), ElfAbi.parse(elfHeader(0x3E)))
        assertEquals(ElfAbiResult.Known("armeabi-v7a", 0x28), ElfAbi.parse(elfHeader(0x28)))
        assertEquals(ElfAbiResult.Known("x86", 0x03), ElfAbi.parse(elfHeader(0x03)))
    }

    @Test
    fun shortHeaderAfterTheMagicIsTooShort() {
        assertEquals(
            ElfAbiResult.TooShort,
            ElfAbi.parse(elfHeader(0xB7).copyOf(ElfAbi.MIN_HEADER_BYTES - 1)),
        )
    }

    @Test
    fun nonElfMagicIsNotElf() {
        assertEquals(ElfAbiResult.NotElf, ElfAbi.parse(elfHeader(0xB7, magic = false)))
        assertEquals(ElfAbiResult.NotElf, ElfAbi.parse(ByteArray(0)))
    }

    @Test
    fun unknownMachineIsReportedWithItsValue() {
        assertEquals(ElfAbiResult.UnknownMachine(0x15), ElfAbi.parse(elfHeader(0x15)))
    }

    @Test
    fun bigEndianElfIsRejectedInsteadOfMisread() {
        val header = elfHeader(0xB7)
        header[ElfAbi.EI_DATA_OFFSET] = 2
        assertEquals(ElfAbiResult.UnsupportedEndianness, ElfAbi.parse(header))
        val state = classify(elf = ElfAbiResult.UnsupportedEndianness, version = null)
        assertTrue(state is FfmpegSetupState.WrongAbi)
        assertTrue(state.detail.contains("big-endian"))
    }

    private fun classify(
        exists: Boolean = true,
        executable: Boolean = true,
        elf: ElfAbiResult? = ElfAbiResult.Known("arm64-v8a", 0xB7),
        version: FfmpegVersionProbe? = FfmpegVersionProbe.Success("ffmpeg version 6.1.1 Copyright\nbuilt with"),
    ): FfmpegSetupState = FfmpegDetection.classify(
        exists = exists,
        executable = executable,
        elfAbi = elf,
        versionResult = version,
        supportedAbis = deviceAbis,
    )

    @Test
    fun missingFileIsNotFound() {
        assertEquals(
            FfmpegSetupState.NotFound("no file at this path"),
            classify(exists = false, executable = false, elf = null, version = null),
        )
    }

    @Test
    fun nonExecutableFileIsNotExecutable() {
        assertTrue(classify(executable = false, version = null) is FfmpegSetupState.NotExecutable)
    }

    @Test
    fun wrongAbiNamesDetectedAndExpected() {
        val state = classify(elf = ElfAbiResult.Known("x86_64", 0x3E), version = null)
        assertTrue(state is FfmpegSetupState.WrongAbi)
        val detail = (state as FfmpegSetupState.WrongAbi).detail
        assertTrue(detail, detail.contains("x86_64"))
        assertTrue(detail, detail.contains("arm64-v8a"))
    }

    @Test
    fun nonElfShortAndUninspectedHeadersAreWrongAbi() {
        assertTrue(classify(elf = ElfAbiResult.NotElf, version = null) is FfmpegSetupState.WrongAbi)
        assertTrue(classify(elf = ElfAbiResult.TooShort, version = null) is FfmpegSetupState.WrongAbi)
        assertTrue(classify(elf = ElfAbiResult.Unreadable("denied"), version = null) is FfmpegSetupState.WrongAbi)
        assertTrue(classify(elf = null, version = null) is FfmpegSetupState.WrongAbi)
    }

    @Test
    fun unknownMachineIsWrongAbi() {
        assertTrue(classify(elf = ElfAbiResult.UnknownMachine(0x15), version = null) is FfmpegSetupState.WrongAbi)
    }

    @Test
    fun validRequiresAZeroExitVersionLine() {
        val state = classify()
        assertEquals(FfmpegSetupState.Valid("ffmpeg version 6.1.1 Copyright"), state)
        assertEquals("ffmpeg version 6.1.1 Copyright", state.versionLine)
    }

    @Test
    fun nonzeroExitIsVersionFailed() {
        val state = classify(version = FfmpegVersionProbe.Failed(1, "ffmpeg version broken\n"))
        assertTrue(state is FfmpegSetupState.VersionFailed)
        assertEquals("ffmpeg version broken", state.versionLine)
    }

    @Test
    fun timeoutIsVersionFailed() {
        assertTrue(classify(version = FfmpegVersionProbe.TimedOut("")) is FfmpegSetupState.VersionFailed)
    }

    @Test
    fun successWithoutVersionLineIsVersionFailed() {
        assertTrue(classify(version = FfmpegVersionProbe.Success("Segmentation fault")) is FfmpegSetupState.VersionFailed)
    }

    @Test
    fun processThrowIsVersionFailed() {
        assertTrue(classify(version = FfmpegVersionProbe.Threw("exec format error")) is FfmpegSetupState.VersionFailed)
    }

    @Test
    fun versionMarkerMustBeInALine() {
        assertNull(FfmpegDetection.versionLine("ffmpeg-version is not printed here"))
        assertEquals("x ffmpeg version 6.1 y", FfmpegDetection.versionLine("x ffmpeg version 6.1 y"))
    }

    private fun status(path: String, source: FfmpegSource, state: FfmpegSetupState) =
        FfmpegCandidateStatus(FfmpegCandidate(path, source), state)

    @Test
    fun firstValidWinsAndRejectedStatusesAreKept() {
        val statuses = listOf(
            status("/typed/ffmpeg", FfmpegSource.USER_INPUT, FfmpegSetupState.WrongAbi("binary is x86_64")),
            status("/native/libffmpeg.so", FfmpegSource.BUNDLED_LIB, FfmpegSetupState.NotFound("no file")),
            status("/data/local/tmp/ffmpeg", FfmpegSource.TMP, FfmpegSetupState.Valid("ffmpeg version 6.1")),
        )
        val tool = FfmpegDetection.firstValid(statuses)
        assertEquals(FfmpegTool("/data/local/tmp/ffmpeg", FfmpegSource.TMP), tool)
        val lookup = FfmpegLookup(tool = tool, ffprobe = null, notes = emptyList(), candidateStatuses = statuses)
        assertEquals(FfmpegSource.TMP, lookup.primaryStatus?.source)
        assertEquals(statuses[0], lookup.candidateStatuses.first { it.source == FfmpegSource.USER_INPUT })
    }

    @Test
    fun primaryStatusPrefersTheTypedPathWhenNothingIsValid() {
        val statuses = listOf(
            status("/native/libffmpeg.so", FfmpegSource.BUNDLED_LIB, FfmpegSetupState.NotFound("no file")),
            status("/typed/ffmpeg", FfmpegSource.USER_INPUT, FfmpegSetupState.VersionFailed("exit 1")),
        )
        val lookup = FfmpegLookup(tool = null, ffprobe = null, notes = emptyList(), candidateStatuses = statuses)
        assertEquals(FfmpegSource.USER_INPUT, lookup.primaryStatus?.source)
    }
}
