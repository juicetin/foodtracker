#!/bin/bash
set -euo pipefail
umask 077
: "${BENCHMARK_GIT_SHA:?}" "${BENCHMARK_CONFIG_SHA256:?}" "${BENCHMARK_APK:?}"
export GRADLE_USER_HOME=/home/me/media/gradle
export JAVA_HOME=$GRADLE_USER_HOME/tooling/jdk21 ANDROID_HOME=/home/me/Android
export PATH="$JAVA_HOME/bin:$PATH"
work=$(mktemp -d /home/me/media/foodtracker/builds/nano-fixed-XXXXXXXX)
# Only committed sources enter the build; no overlay from the app or earlier probes.
git archive "$BENCHMARK_GIT_SHA:benchmark/nano" | tar -x -C "$work"
cd "$work"
printf '%s\n' "$BENCHMARK_GIT_SHA" > src/main/assets/benchmark-git-sha.txt
printf '%s\n' "$BENCHMARK_CONFIG_SHA256" > src/main/assets/benchmark-config-sha256.txt
"$GRADLE_USER_HOME/tooling/gradle-8.14.3/bin/gradle" --max-workers=4 --no-build-cache assembleDebug
set -C
cat build/outputs/apk/debug/FoodtrackerBaseline-debug.apk > "$BENCHMARK_APK"
