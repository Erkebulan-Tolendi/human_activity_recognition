#!/bin/sh
# Double-click to let devices in the same Wi-Fi open the website.
sh "$(dirname "$0")/start.sh" --share "$@" || { printf 'Press Enter to close this window. '; read -r _; }
