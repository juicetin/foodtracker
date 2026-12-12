#!/usr/bin/env bash
# Reusable adb test helpers for Pixel 9 Pro
# Usage: source scripts/adb-test/helpers.sh

SERIAL="${ADB_SERIAL:-48181FDAP00A1U}"
PKG="com.jtingexpo.mobile"
SCREENSHOT="/tmp/pixel9_screen.png"

adb_cmd() { adb -s "$SERIAL" "$@"; }
screenshot() { adb_cmd exec-out screencap -p > "$SCREENSHOT" && echo "$SCREENSHOT"; }
tap_element() {
  # Usage: tap_element "content-desc text"
  local desc="$1"
  local bounds
  bounds=$(adb_cmd exec-out uiautomator dump /dev/tty 2>/dev/null \
    | grep -oP "content-desc=\"${desc}\"[^>]*bounds=\"\[[0-9,]+\]\[[0-9,]+\]\"" \
    | grep -oP 'bounds="\[\K[0-9,]+' | head -1)
  if [ -z "$bounds" ]; then
    echo "ERROR: element '$desc' not found" >&2
    return 1
  fi
  local x1 y1 x2 y2
  IFS=',' read -r x1 y1 <<< "$bounds"
  # Get second pair
  local bounds2
  bounds2=$(adb_cmd exec-out uiautomator dump /dev/tty 2>/dev/null \
    | grep -oP "content-desc=\"${desc}\"[^>]*bounds=\"\[[0-9,]+\]\[([0-9]+),([0-9]+)\]\"" \
    | grep -oP '\]\[\K[0-9,]+' | head -1)
  IFS=',' read -r x2 y2 <<< "$bounds2"
  local cx=$(( (x1 + x2) / 2 ))
  local cy=$(( (y1 + y2) / 2 ))
  echo "Tapping '$desc' at ($cx, $cy)"
  adb_cmd shell input tap "$cx" "$cy"
}
tap_coords() { adb_cmd shell input tap "$1" "$2"; }
get_bounds() {
  # Usage: get_bounds "content-desc text" → prints "x1,y1,x2,y2"
  local desc="$1"
  adb_cmd exec-out uiautomator dump /dev/tty 2>/dev/null \
    | grep -oP "content-desc=\"${desc}\"[^>]*bounds=\"\[([0-9]+),([0-9]+)\]\[([0-9]+),([0-9]+)\]\"" \
    | grep -oP '\[([0-9]+),([0-9]+)\]\[([0-9]+),([0-9]+)\]' \
    | head -1 | tr -d '[]' | tr '][' ','
}
get_center() {
  # Usage: get_center "content-desc text" → prints "cx cy"
  local raw
  raw=$(get_bounds "$1")
  if [ -z "$raw" ]; then echo "NOT_FOUND"; return 1; fi
  IFS=',' read -r x1 y1 x2 y2 <<< "$raw"
  echo "$(( (x1+x2)/2 )) $(( (y1+y2)/2 ))"
}
wait_for_element() {
  # Usage: wait_for_element "content-desc" [timeout_secs]
  local desc="$1" timeout="${2:-15}" elapsed=0
  while [ $elapsed -lt $timeout ]; do
    if adb_cmd exec-out uiautomator dump /dev/tty 2>/dev/null | grep -q "content-desc=\"${desc}\""; then
      echo "Found '$desc' after ${elapsed}s"
      return 0
    fi
    sleep 1
    elapsed=$((elapsed+1))
  done
  echo "TIMEOUT waiting for '$desc' after ${timeout}s" >&2
  return 1
}
app_restart() {
  adb_cmd shell am force-stop "$PKG"
  adb_cmd logcat -c
  sleep 1
  adb_cmd shell am start -n "$PKG/.MainActivity"
  sleep 6
  echo "App restarted"
}
js_logs() { adb_cmd logcat -d | grep "ReactNativeJS" | tail -"${1:-30}"; }
js_errors() { adb_cmd logcat -d | grep "ReactNativeJS" | grep -iE "error|warn|GeminiNano|scanFood|mock"; }
clear_logs() { adb_cmd logcat -c; }
