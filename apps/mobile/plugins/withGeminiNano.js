const { withProjectBuildGradle } = require('@expo/config-plugins');

// Expo recreates android/ on clean prebuild. Keep the compiler and schema
// processor on the same versions as the checked-in native project.
module.exports = function withGeminiNano(config) {
  return withProjectBuildGradle(config, (project) => {
    const gradle = project.modResults;
    if (gradle.contents.includes('com.google.devtools.ksp.gradle.plugin')) {
      return project;
    }

    const kotlin = "classpath('org.jetbrains.kotlin:kotlin-gradle-plugin')";
    if (!gradle.contents.includes(kotlin)) {
      throw new Error('Cannot configure Gemini Nano: Expo Kotlin classpath not found');
    }
    gradle.contents = gradle.contents
      .replace('buildscript {', `ext {
  minSdkVersion = 26
  compileSdkVersion = 36
  targetSdkVersion = 35
}

buildscript {
  ext.kotlinVersion = '2.3.21'
  ext.kspVersion = '2.3.6'`)
      .replace(kotlin, `classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:$kotlinVersion")
    classpath("com.google.devtools.ksp:com.google.devtools.ksp.gradle.plugin:$kspVersion")`);
    return project;
  });
};
