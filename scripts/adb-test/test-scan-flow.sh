#!/usr/bin/env bash
# Test: Debug screen scan vs normal flow scan on same image
# Prereq: app must be installed on device, source helpers.sh first
set -euo pipefail
source "$(dirname "$0")/helpers.sh"

echo "=== STEP 1: Restart app ==="
app_restart

echo "=== STEP 2: Navigate to debug screen ==="
# Today tab → Profile tab → scroll to Gemini Nano Test
sleep 2

# Tap Profile tab (bottom-right)
if wait_for_element "Profile" 5; then
  read -r cx cy <<< "$(get_center "Profile")"
  tap_coords "$cx" "$cy"
  sleep 1
fi

# Scroll down to find AI Models section
adb_cmd shell input swipe 480 1800 480 400 300
sleep 1
adb_cmd shell input swipe 480 1800 480 400 300
sleep 1

# Tap Gemini Nano Test
if wait_for_element "Gemini Nano Test" 5; then
  read -r cx cy <<< "$(get_center "Gemini Nano Test")"
  tap_coords "$cx" "$cy"
  sleep 2
  echo "On debug screen"
else
  echo "FAIL: Cannot find Gemini Nano Test"
  exit 1
fi

echo "=== STEP 3: Pick photo on debug screen ==="
if wait_for_element "Gallery" 5; then
  read -r cx cy <<< "$(get_center "Gallery")"
  tap_coords "$cx" "$cy"
  sleep 3
  echo "Gallery picker open"
else
  echo "FAIL: Cannot find Gallery button"
  exit 1
fi

# Select first photo (top-left in picker grid)
# Photo picker grid starts around y=693 based on prior dumps
tap_coords 159 755
sleep 1

# Tap Done
if wait_for_element "Done" 3; then
  read -r cx cy <<< "$(get_center "Done")"
  tap_coords "$cx" "$cy"
  sleep 2
  echo "Photo selected"
else
  echo "Photo selected (single-tap mode)"
fi

echo "=== STEP 4: Run +Weights test (same prompt as production) ==="
clear_logs
if wait_for_element "+ Weights" 5; then
  read -r cx cy <<< '$(get_center "+ Weights")'
  # Fallback: use known position from prior dump
  tap_coords 702 1030
  echo "Running +Weights test..."
  sleep 20
  echo "=== DEBUG SCREEN LOGS ==="
  js_errors
  screenshot
  echo "Screenshot: $SCREENSHOT"
else
  echo "FAIL: Cannot find +Weights button"
  exit 1
fi

echo ""
echo "=== STEP 5: Go back to diary ==="
adb_cmd shell input keyevent KEYCODE_BACK
sleep 1
adb_cmd shell input keyevent KEYCODE_BACK
sleep 1

# Tap Today tab
if wait_for_element "Today" 3; then
  read -r cx cy <<< "$(get_center "Today")"
  tap_coords "$cx" "$cy"
  sleep 1
fi

echo "=== STEP 6: Normal flow — FAB → AddFood → From Gallery ==="
# Tap FAB (+)
if wait_for_element "\\+" 3; then
  read -r cx cy <<< "$(get_center "\\+")"
  tap_coords "$cx" "$cy"
  sleep 2
fi

clear_logs

# Tap From Gallery
if wait_for_element "From Gallery" 5; then
  read -r cx cy <<< "$(get_center "From Gallery")"
  tap_coords "$cx" "$cy"
  sleep 3
  echo "Gallery picker open (normal flow)"
else
  echo "FAIL: Cannot find From Gallery"
  exit 1
fi

# Select same first photo
tap_coords 159 755
sleep 1

if wait_for_element "Done" 3; then
  read -r cx cy <<< "$(get_center "Done")"
  tap_coords "$cx" "$cy"
  echo "Photo selected, scanning..."
fi

# Wait for scan to complete
sleep 25

echo "=== STEP 7: Check results ==="
echo "=== NORMAL FLOW LOGS ==="
js_errors
echo ""
echo "=== ALL JS LOGS ==="
js_logs 40
screenshot
echo "Screenshot: $SCREENSHOT"
