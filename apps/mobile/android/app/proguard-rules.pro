# Add project specific ProGuard rules here.
# By default, the flags in this file are appended to flags specified
# in /usr/local/Cellar/android-sdk/24.3.3/tools/proguard/proguard-android.txt
# You can edit the include path and order by changing the proguardFiles
# directive in build.gradle.
#
# For more details, see
#   http://developer.android.com/guide/developing/tools/proguard.html

# react-native-reanimated
-keep class com.swmansion.reanimated.** { *; }
-keep class com.facebook.react.turbomodule.** { *; }

# Add any project specific keep options here:

# ML Kit GenAI Structured Output — schema classes use reflection-based deserialization;
# without keep rules release builds fail to parse responses (per ML Kit docs).
-keep class expo.modules.geminanano.FoodIdentification { *; }
-keep class expo.modules.geminanano.Dish { *; }
-keep class expo.modules.geminanano.Ingredient { *; }
