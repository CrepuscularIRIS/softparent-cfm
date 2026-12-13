#!/usr/bin/env bash
# Run from the release root. Existing files must match the published SHA-256.
set -eu
python3 "$(dirname "$0")/../src/softparent_cfm/weights.py" "${1:-weights}"
