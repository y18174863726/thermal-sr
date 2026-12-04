plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.hecsion.thermalimagingdemo"
    compileSdk {
        version = release(36)
    }

    defaultConfig {
        applicationId = "com.hecsion.thermalimagingdemo"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    signingConfigs {
        create("h5") {
            storeFile = file("../keystore/release_h5.jks")
            storePassword = "123456"
            keyAlias = "key0"
            keyPassword = "123456"
        }
    }
    flavorDimensions += listOf("model")
    productFlavors {
        create("h5r") {
            dimension = "model"
            signingConfig = signingConfigs.getByName("h5")
        }
    }
    buildTypes {
        debug {
            signingConfig = null
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        release {
            signingConfig = null
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    buildFeatures {
        viewBinding = true
        buildConfig = true
    }
    androidResources {
        noCompress += "tflite"
    }
}

dependencies {
    implementation(libs.appcompat)
    implementation(libs.material)
    testImplementation(libs.junit)
    androidTestImplementation(libs.ext.junit)
    androidTestImplementation(libs.espresso.core)

    implementation(fileTree("libs") { include("*.aar") })
    implementation("com.jakewharton.timber:timber:5.0.1")
    implementation("com.google.guava:guava:33.4.0-android")
    implementation("com.fasterxml.jackson.core:jackson-annotations:2.18.0")
    implementation("org.apache.commons:commons-collections4:4.5.0")
    implementation("com.tencent:mmkv:1.3.9")
    implementation("org.tensorflow:tensorflow-lite:2.14.0")
}