Optional ffmpeg for the debug benchmark menu
=============================================

Drop a static ffmpeg build here as   <abi>/libffmpeg.so   (for example
x86_64/libffmpeg.so or arm64-v8a/libffmpeg.so) and an optional
<abi>/libffprobe.so next to it.

Why here: on API 29+ an app cannot execute binaries stored in its own data
directory, so the old "extract an asset into filesDir" route cannot work. The
native library directory is the one app-owned location the platform still
allows to execute, and the debug manifest sets extractNativeLibs=true so these
files are unpacked there at install time (see app/src/debug/AndroidManifest.xml).

The benchmark menu searches, in order:
  1. an absolute path typed on the screen,
  2. <nativeLibraryDir>/libffmpeg.so (this directory),
  3. /data/local/tmp/ffmpeg (if the device permits executing from there).

Do NOT commit the binary: this placeholder is the only tracked file here.

Without an ffmpeg binary the ffmpeg contender and the video fixture stay
disabled with explicit install instructions in the app - nothing is skipped
silently. See apps/android/README.md, section "Debug benchmark menu".
