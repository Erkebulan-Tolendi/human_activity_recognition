#!/bin/sh
# macOS opens .command files in Terminal on double-click.
sh "$(dirname "$0")/start.sh" "$@" || { printf 'Press Enter to close this window. '; read -r _; }
