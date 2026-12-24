#!/usr/bin/env bash
# Run after gh auth login, from the project root.
set -euo pipefail
owner=$(gh api user --jq .login)
repo="$owner/mlops-hw1"
if ! git remote get-url origin >/dev/null 2>&1; then
  gh repo create "$repo" --public --source=. --remote=origin
fi
case "$(git remote get-url origin)" in
  "git@github.com:$repo.git"|"https://github.com/$repo.git"|"https://github.com/$repo") ;;
  *) echo "Unexpected origin. Expected $repo" >&2; exit 1 ;;
esac
git push -u origin main
echo "https://github.com/$repo/actions"
