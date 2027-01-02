# In-tree JNI binding layer (`uniffi.fastconv_ffi` package, retained name):
# the native library resolves `NativeBridge.nativeDispatch` and the
# observer adapter's `onProgress`/`isCancelled` methods by name at runtime,
# so neither the binding classes nor their members may be renamed or
# stripped in release builds.
-keep class uniffi.fastconv_ffi.** { *; }
-keep interface uniffi.fastconv_ffi.** { *; }
