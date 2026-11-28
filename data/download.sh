#!/usr/bin/env bash
# Downloads the public NAB series and labels used by this project.
set -e
cd "$(dirname "$0")"
BASE=https://raw.githubusercontent.com/numenta/NAB/master
curl -sfLO $BASE/data/realKnownCause/machine_temperature_system_failure.csv
curl -sfLO $BASE/labels/combined_windows.json
echo "done"
