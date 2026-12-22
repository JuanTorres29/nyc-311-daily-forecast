#!/usr/bin/env bash
# Keeps one alert at a time: opens it when a check fails, adds a note each day it lasts, closes it when all is well.
# Usage: alert.sh <success|failure>, with GH_TOKEN and RUN (the address of this run) in the environment.
set -euo pipefail

if [ "$1" != success ]; then
  failed="- **The run did not finish.** The page keeps yesterday's forecast."
else
  failed=$(jq -r '.[] | select(.passed | not) | "- **\(.name)**: no. \(.detail)."' site/checks.json)
fi
open=$(gh issue list --label alert --state open --json number --jq '.[0].number // empty')

if [ -n "$failed" ] && [ -z "$open" ]; then
  gh label create alert --color C2410C --description "A check failed" --force
  gh issue create --label alert --title "The forecast needs a look" --body "$failed

[This run]($RUN)"
elif [ -n "$failed" ]; then
  gh issue comment "$open" --body "Still open today.

$failed

[This run]($RUN)"
elif [ -n "$open" ]; then
  gh issue close "$open" --comment "All checks passed again. [This run]($RUN)"
fi
