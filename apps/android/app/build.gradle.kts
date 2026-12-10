import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.fastconv.android"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.fastconv.Fastconv"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        // Only package ABIs that actually ship a conversion engine. JNA's AAR
        // carries x86_64/armeabi-v7a natives, but build-native.sh installs
        // libfastconv_ffi.so only for the ABIs it built; without this filter the
        // APK would advertise unsupported ABIs and fail at the first native call.
        // x86_64 is included whenever the script has built it.
        val builtAbis = listOf("arm64-v8a", "x86_64")
            .filter { project.file("src/main/jniLibs/$it/libfastconv_ffi.so").isFile }
        ndk {
            abiFilters += builtAbis.ifEmpty { listOf("arm64-v8a") }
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

// Full assertion messages and stack traces on CI test failures; the default
// SHORT format only prints "AssertionError at File.kt:line".
tasks.withType<org.gradle.api.tasks.testing.Test>().configureEach {
    testLogging {
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
