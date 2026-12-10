// Standalone Android build: intentionally not part of the Cargo workspace.
// The native library and UniFFI bindings are produced by
// `scripts/build-native.sh` before Gradle assembles the app.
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
