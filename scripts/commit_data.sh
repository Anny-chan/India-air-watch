#!/usr/bin/env bash
# Commit and push the project's data folders from a workflow.
#
#   bash scripts/commit_data.sh "Daily run 2026-03-10"
#
# Does nothing when there is nothing new. If someone pushed in the meantime, it updates the local
# branch and tries again, so a data commit is never lost to a race. Folders that do not exist yet
# (a first run has no ledger) are skipped.
set -euo pipefail

message="${1:?usage: commit_data.sh <commit message>}"
branch="${GITHUB_REF_NAME:-main}"
pause="${COMMIT_RETRY_SECONDS:-5}"

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

for folder in data ledger reports; do
  if [ -d "$folder" ]; then
    git add -- "$folder"
  fi
done
if git diff --cached --quiet; then
  echo "Nothing new to commit."
  exit 0
fi
git commit --quiet -m "$message"

for attempt in 1 2 3 4 5; do
  if git push --quiet origin "HEAD:${branch}"; then
    echo "Pushed to ${branch}."
    exit 0
  fi
  echo "Push rejected (attempt ${attempt} of 5); updating and trying again."
  git pull --quiet --rebase origin "${branch}"
  sleep $((attempt * pause))
done
echo "::error title=Could not save the data::The push was rejected five times in a row."
exit 1
