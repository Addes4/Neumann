#!/usr/bin/env bash
# Keep an OpenCode agent (Codex model) working through docs/notes/OVERNIGHT.md until a deadline.
#
#   scripts/overnight.sh                 # 6 hours, openai/gpt-6.1-sol
#   HOURS=5 MODEL=openai/gpt-6.1-sol scripts/overnight.sh
#
# Each `opencode run` is one agent turn. When a turn ends, the script re-prompts the same session to continue,
# until the deadline or until the agent creates logs/overnight.done. Leave the lid open and the charger in:
# caffeinate keeps the Mac awake while this runs, but closing the lid still sleeps it.

set -u
cd "$(dirname "$0")/.."

HOURS="${HOURS:-6}"
MODEL="${MODEL:-openai/gpt-6.1-sol}"
SESSION="ses_neumannovernight$(date +%Y%m%d%H%M)"
LOG="logs/overnight.log"
MINUTES="${MINUTES:-$(( HOURS * 60 ))}"
DEADLINE=$(( $(date +%s) + MINUTES * 60 ))

mkdir -p logs
rm -f logs/overnight.done
caffeinate -is -w $$ &

say() {
    echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"
}

say "start: model $MODEL, session $SESSION, until $(date -r "$DEADLINE" +%H:%M)"
turn=0
while [ "$(date +%s)" -lt "$DEADLINE" ] && [ ! -f logs/overnight.done ]; do
    turn=$(( turn + 1 ))
    minutes_left=$(( (DEADLINE - $(date +%s)) / 60 ))
    if [ "$turn" -eq 1 ]; then
        prompt="Start the overnight run. Read docs/notes/OVERNIGHT.md and AGENTS.md, then work through the queue. About $minutes_left minutes left."
    else
        prompt="Continue the overnight queue in docs/notes/OVERNIGHT.md where you left off (check docs/notes/MORNING.md and git log for what is done). About $minutes_left minutes left. If you are waiting on a Modal job, work on another queue item, or run 'sleep 600' and check again."
    fi
    say "turn $turn ($minutes_left min left)"
    started=$(date +%s)
    opencode run --auto -m "$MODEL" -s "$SESSION" "$prompt" >> "$LOG" 2>&1
    status=$?
    took=$(( $(date +%s) - started ))
    say "turn $turn ended: exit $status after ${took}s"
    if [ -f logs/overnight.done ]; then
        break
    elif [ "$took" -lt 60 ]; then
        # A turn that ends within a minute usually means an error (rate limit, network): back off.
        sleep 300
    else
        sleep 20
    fi
done
say "done: $( [ -f logs/overnight.done ] && echo 'agent finished the queue' || echo 'deadline reached' )"
