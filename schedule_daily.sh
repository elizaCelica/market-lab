#!/bin/bash
# schedule_daily.sh — run daily_run.py automatically every weekday evening on this Mac.
#
#   ./schedule_daily.sh install     # turn it on
#   ./schedule_daily.sh uninstall   # turn it off
#   ./schedule_daily.sh run-now     # run it once right now, the same way the schedule would
#   ./schedule_daily.sh status      # is it set up?
#
# How it works: macOS has a built-in scheduler called launchd. This script writes a small
# settings file (a "plist") into ~/Library/LaunchAgents telling launchd to run daily_run.py
# at the time below. If the Mac is asleep at that time, it runs when the Mac wakes up.
# Output goes to logs/daily.log in this folder.
#
# TRY THIS: change HOUR and MINUTE, then run  ./schedule_daily.sh install  again.
# (US markets close at 4:00 PM Eastern; prices are usually settled by about 5 PM.)

HOUR=17
MINUTE=30

set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
LABEL="com.marketlab.daily"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
PY="$DIR/.venv/bin/python"
DOMAIN="gui/$(id -u)"

weekday_entries() {
  for day in 1 2 3 4 5; do   # Monday..Friday
    echo "    <dict><key>Weekday</key><integer>$day</integer><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>"
  done
}

case "$1" in
  install)
    if [ ! -x "$PY" ]; then
      echo "Couldn't find $PY. Set up the project first (see README: python3 -m venv .venv ...)."
      exit 1
    fi
    mkdir -p "$HOME/Library/LaunchAgents" "$DIR/logs"
    cat > "$PLIST" <<PLIST_END
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PY</string>
    <string>$DIR/daily_run.py</string>
  </array>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>StartCalendarInterval</key>
  <array>
$(weekday_entries)
  </array>
  <key>StandardOutPath</key><string>$DIR/logs/daily.log</string>
  <key>StandardErrorPath</key><string>$DIR/logs/daily.log</string>
</dict>
</plist>
PLIST_END
    launchctl bootout "$DOMAIN" "$PLIST" 2>/dev/null || true
    launchctl bootstrap "$DOMAIN" "$PLIST"
    printf "Scheduled: weekdays at %d:%02d. Log: %s/logs/daily.log\n" "$HOUR" "$MINUTE" "$DIR"
    ;;
  uninstall)
    launchctl bootout "$DOMAIN" "$PLIST" 2>/dev/null || true
    rm -f "$PLIST"
    echo "Daily run turned off."
    ;;
  run-now)
    launchctl kickstart "$DOMAIN/$LABEL" && echo "Started. Check logs/daily.log in a minute."
    ;;
  status)
    if launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1; then
      echo "Daily run is ON. Last lines of the log:"; tail -n 5 "$DIR/logs/daily.log" 2>/dev/null || echo "(no runs yet)"
    else
      echo "Daily run is OFF. Turn it on with: ./schedule_daily.sh install"
    fi
    ;;
  *)
    echo "Usage: ./schedule_daily.sh install | uninstall | run-now | status"
    ;;
esac
