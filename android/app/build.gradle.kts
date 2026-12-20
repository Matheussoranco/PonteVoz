plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.livetranslator"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.livetranslator"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0-prototype"

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
    }

    // Conditional release signing: if all PONTEVOZ_* env vars are set,
    // sign the release APK. Otherwise, produce an unsigned release APK.
    // This allows local unsigned builds and CI to fail clearly if secrets
    // are missing (required for a real release).
    val keystorePath = System.getenv("PONTEVOZ_KEYSTORE_PATH")
    val storePassword = System.getenv("PONTEVOZ_KEYSTORE_STORE_PASSWORD")
    val keyAlias = System.getenv("PONTEVOZ_KEY_ALIAS")
    val keyPassword = System.getenv("PONTEVOZ_KEY_PASSWORD")
    val canSign = keystorePath != null && storePassword != null && keyAlias != null && keyPassword != null

    signingConfigs {
        if (canSign) {
            create("release") {
                storeFile = file(keystorePath)
                storePassword = storePassword
                keyAlias = keyAlias
                keyPassword = keyPassword
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (canSign) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.02.00")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.apache.commons:commons-compress:1.27.1")
}
