Manual ffmpeg drop-in for the debug benchmark menu (optional)
==============================================================

Debug builds stage the newest upstream ffmpeg automatically via
scripts/build-debug-ffmpeg.sh (Gradle task stageBundledDebugFfmpeg, hooked
into mergeDebugNativeLibs; opt out with -PfastconvBundleFfmpeg=false). It
lands in app/build/generated/debugFfmpeg/jniLibs/<abi>/libffmpeg.so.

This directory remains the manual drop-in alternative: place a static
Android ffmpeg build here as <abi>/libffmpeg.so (x86_64 or arm64-v8a) and
an optional <abi>/libffprobe.so next to it. Do not use both routes for the
same ABI (duplicate native library entries fail packaging).

Why here: on API 29+ an app cannot execute binaries stored in its own data
directory, so the old "extract an asset into filesDir" route cannot work. The
native library directory is the one app-owned location the platform still
allows to execute, and the debug manifest sets extractNativeLibs=true so these
files are unpacked there at install time (see app/src/debug/AndroidManifest.xml).

The benchmark menu searches, in order:
  1. <nativeLibraryDir>/libffmpeg.so (bundled debug binary),
  2. an absolute path typed on the screen or picked through the SAF picker,
  3. ffmpeg in the app external files directory,
  4. /data/local/tmp/ffmpeg (if the device permits executing from there),
  5. ffmpeg found on the process PATH.

Do NOT commit the binary: this placeholder is the only tracked file here.

Release builds never bundle ffmpeg and have no benchmark menu. See
apps/android/README.md, section "Debug benchmark menu".
