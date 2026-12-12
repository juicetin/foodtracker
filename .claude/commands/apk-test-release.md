Run this bash script from the repo root to build and serve the release APK:

```bash
#!/usr/bin/env bash
set -e

REPO_ROOT="$(git rev-parse --show-toplevel)"
SHARED="/home/me/media/claude-shared-files"
URL="http://100.78.19.90:8888/foodtracker-release.apk"

echo "Building release APK..."
cd "$REPO_ROOT/apps/mobile"
GRADLE_USER_HOME=/home/me/media/gradle ./android/gradlew -p android assembleRelease

echo "Copying to file server..."
cp android/app/build/outputs/apk/release/app-release.apk "$SHARED/foodtracker-release.apk"

if ! lsof -i :8888 > /dev/null 2>&1; then
  echo "Starting file server..."
  cd "$SHARED" && nohup python3 -m http.server 8888 --bind 0.0.0.0 > /dev/null 2>&1 &
fi

echo "Ready: $URL"
```

Save this as a script, e.g. `scripts/apk-test-release.sh`, and run it directly. No AI needed.
