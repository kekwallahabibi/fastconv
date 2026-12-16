Optional ffmpeg for the debug benchmark menu
=============================================

Drop a static ffmpeg build here as   ffmpeg/<abi>/ffmpeg   (for example
ffmpeg/x86_64/ffmpeg or ffmpeg/arm64-v8a/ffmpeg) to have the app extract it to
its files directory on first use. The benchmark menu also searches a typed
path, <filesDir>/ffmpeg/ffmpeg and /data/local/tmp/ffmpeg, in that order.

Do NOT commit the binary: this placeholder is the only tracked file. Keep the
executable out of git (it is only read from this directory at build time).

Without an ffmpeg binary the ffmpeg contender and the video fixture stay
disabled with explicit install instructions in the app - nothing is skipped
silently. See apps/android/README.md, section "Debug benchmark menu".
