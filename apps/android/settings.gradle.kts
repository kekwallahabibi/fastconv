// Standalone Android build: intentionally not part of the Cargo workspace.
// The native library is produced by `scripts/build-native.sh` (the
// Kotlin JNI binding layer is maintained source) before Gradle assembles the app.
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "fastconv-android"
include(":app")
