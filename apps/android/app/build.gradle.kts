import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

// Only package ABIs that actually ship a conversion engine. JNA's AAR
// carries x86_64/armeabi-v7a natives, but build-native.sh installs
// libfastconv_ffi.so only for the ABIs it built; without this filter the
// APK would advertise unsupported ABIs and fail at the first native call.
// x86_64 is included whenever the script has built it.
val packagedAbis = listOf("arm64-v8a", "x86_64")
    .filter { project.file("src/main/jniLibs/$it/libfastconv_ffi.so").isFile }
    .ifEmpty { listOf("arm64-v8a") }

// Debug builds bundle the newest upstream ffmpeg (built static for bionic by
// scripts/build-debug-ffmpeg.sh) so the on-device benchmark menu can run
// live comparisons without a user-supplied binary. The script caches by
// recorded version+hash, so repeat builds only re-check the release listing.
// Opt out for offline local builds with -PfastconvBundleFfmpeg=false (the
// staged binaries are then removed and discovery falls back to
// user-supplied binaries only). Release builds never stage ffmpeg.
val bundleDebugFfmpeg = providers.gradleProperty("fastconvBundleFfmpeg")
    .map { raw ->
        raw.toBooleanStrictOrNull()
            ?: error("fastconvBundleFfmpeg must be 'true' or 'false', got '$raw'")
    }
    .getOrElse(true)
val bundledFfmpegOutDir = layout.buildDirectory.dir("generated/debugFfmpeg/jniLibs")

android {
    namespace = "com.fastconv.android"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.fastconv.Fastconv"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += packagedAbis
        }
    }

    sourceSets {
        named("debug") {
            // Staged by stageBundledDebugFfmpeg (scripts/build-debug-ffmpeg.sh)
            // as <abi>/libffmpeg.so; the default src/debug/jniLibs directory
            // stays available for a manually dropped binary.
            jniLibs.srcDir(bundledFfmpegOutDir)
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
        debug {
            // Unit tests and CI assemble this variant; keep it unminified so
            // stack traces map 1:1 onto the Kotlin sources.
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.ui.tooling.preview)
    implementation(libs.compose.material3)
    implementation(libs.compose.material.icons.core)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.datastore.preferences)
    implementation(libs.androidx.documentfile)
    implementation(libs.kotlinx.coroutines.android)

    // `@aar` selects the Android variant of JNA; the version stays catalog-owned.
    implementation("net.java.dev.jna:jna:${libs.versions.jna.get()}@aar")

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
    // Host-JVM tests need the plain jar, not the Android AAR.
    testImplementation(libs.jna)
}

// Stages the bundled debug ffmpeg before native libraries are merged into
// the debug APK. Deliberately no declared inputs/outputs: the script itself
// resolves the newest upstream release and skips cached rebuilds by its
// recorded version+hash stamp, which a Gradle up-to-date check cannot see.
// A failed stage (network, signature, build) fails the debug build loudly
// unless the bundle was opted out with -PfastconvBundleFfmpeg=false, in
// which case the script only removes any previously staged binaries.
val stageBundledDebugFfmpeg by tasks.registering(Exec::class) {
    description = "Builds the newest static ffmpeg for Android and stages it into debug builds."
    group = "build"
    val stageScript = rootProject.file("scripts/build-debug-ffmpeg.sh")
    val outDir = bundledFfmpegOutDir.get().asFile
    if (bundleDebugFfmpeg) {
        commandLine(
            "bash", stageScript.absolutePath,
            "--abi", packagedAbis.joinToString(","),
            "--out-dir", outDir.absolutePath,
        )
    } else {
        commandLine("bash", stageScript.absolutePath, "--clean", "--out-dir", outDir.absolutePath)
    }
}

// Both consumers depend on the staging task: mergeDebugJniLibFolders
// collects the debug jniLibs source dirs into MERGED_JNI_LIBS, and
// mergeDebugNativeLibs consumes that. Depending only on the latter leaves
// the two siblings unordered, so a clean build could merge the folders
// before the script staged the binaries and ship an APK without them.
tasks.matching { it.name == "mergeDebugJniLibFolders" || it.name == "mergeDebugNativeLibs" }
    .configureEach { dependsOn(stageBundledDebugFfmpeg) }

// Full assertion messages and stack traces on CI test failures; the default
// SHORT format only prints "AssertionError at File.kt:line".
tasks.withType<org.gradle.api.tasks.testing.Test>().configureEach {
    testLogging {
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
