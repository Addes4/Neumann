#!/usr/bin/env bash
# One-screen status of the parallel OpenCode agents (worktrees in ../Neumann-wt) and running Modal apps.
#   scripts/agents_status.sh            # once
#   while true; do clear; scripts/agents_status.sh; sleep 20; done
WT="$(cd "$(dirname "$0")/../.." && pwd)/Neumann-wt"
BASE=7257102
date +%H:%M:%S
for dir in "$WT"/*/; do
    b=$(basename "$dir"); log="$dir/logs/agent.log"
    done_flag=$([ -f "$dir/logs/agent.done" ] && echo "DONE" || echo "working")
    commits=$(git -C "$dir" log --oneline "$BASE"..HEAD 2>/dev/null | wc -l | tr -d ' ')
    echo
    echo "== $b  [$done_flag]  $commits commit(s); last: $(git -C "$dir" log -1 --format=%s "$BASE"..HEAD 2>/dev/null)"
    # Last few lines of the agent's own words and actions, colour codes stripped.
    sed -E 's/\x1b\[[0-9;]*m//g' "$log" 2>/dev/null | grep -vE '^\s*$|^> build' | tail -4 | cut -c1-160 | sed 's/^/   /'
done
echo
echo "== Modal apps running"
modal app list 2>/dev/null | grep -E "ephem|running" | awk '{print "   " $1}' || true
