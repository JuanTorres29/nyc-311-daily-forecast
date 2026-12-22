#!/usr/bin/env bash
# Keeps one alert at a time: opens it when something fails, adds a note each day it lasts, closes it when all is well.
# It reads four variables: RESULT (success or failure), FAILED (the checks that failed, as JSON), RUN (the address of
# this run) and GH_TOKEN.
set -euo pipefail

if [ "$RESULT" != success ]; then
  problems="- **The run did not finish.** The page keeps yesterday's forecast."
else
  problems=$(jq -r '.[] | "- **\(.name)**: no. \(.detail)."' <<< "$FAILED")
fi
open=$(gh issue list --label alert --state open --json number --jq '.[0].number // empty')

if [ -n "$problems" ] && [ -z "$open" ]; then
  gh label create alert --color C2410C --description "A check failed" --force
  gh issue create --label alert --assignee "$GITHUB_REPOSITORY_OWNER" --title "The forecast needs a look" --body "$problems

[This run]($RUN)"
elif [ -n "$problems" ]; then
  gh issue comment "$open" --body "Still open today.

$problems

[This run]($RUN)"
elif [ -n "$open" ]; then
  gh issue close "$open" --comment "All checks passed again. [This run]($RUN)"
fi
