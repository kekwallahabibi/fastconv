# JNA reaches the Android native dispatcher reflectively and through JNI.
-keep class com.sun.jna.** { *; }
-keep interface com.sun.jna.** { *; }
-dontwarn com.sun.jna.**

# UniFFI generated scaffolding: JNA direct-mapped natives and callback vtables
# are looked up by name at runtime.
-keep class uniffi.fastconv_ffi.** { *; }
-keep interface uniffi.fastconv_ffi.** { *; }
