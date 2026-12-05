#!/usr/bin/env bash
# Keep one OpenCode agent working on one task in its own git worktree until it is done or time runs out.
#
#   scripts/agent_loop.sh <worktree dir> <branch> <model> <prompt file>
#
# Env: WRAP (HH:MM, default 12:15) sends a "stop GPU runs, write the report" message; STOP (default 12:35) ends
# re-prompting. The agent ends the loop early by creating logs/agent.done in its worktree.

set -u
DIR="$1"; BRANCH="$2"; MODEL="$3"; PROMPT_FILE="$4"
WRAP="${WRAP:-12:15}"; STOP="${STOP:-12:35}"; REPORT="${REPORT:-docs/$BRANCH-report.md}"; REPORT_BY="${REPORT_BY:-12:30}"
cd "$DIR" || exit 1
mkdir -p logs
LOG="logs/agent.log"
SESSION="${SESSION:-ses_neumann${BRANCH//-/}$(date +%H%M)}"  # set SESSION (and FIRST_MSG) to resume
at() { date -j -f "%H:%M:%S" "$1:00" +%s; }
WRAP_TS=$(at "$WRAP"); STOP_TS=$(at "$STOP")
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
rm -f logs/agent.done
echo "$SESSION" > logs/session.txt

# At WRAP, queue a wrap-up message in the same session (picked up after the agent's current step).
(
    sleep $(( WRAP_TS - $(date +%s) > 0 ? WRAP_TS - $(date +%s) : 0 ))
    [ -f logs/agent.done ] && exit 0
    opencode run --auto -m "$MODEL" -s "$SESSION" "It is $WRAP: stop starting GPU runs. Let a run finish only if it ends within 5 minutes, otherwise stop it (only apps you started, logs/modal-apps.txt). Pull what you have, write $REPORT with whatever is validated and what isn't, commit on $BRANCH, then create logs/agent.done." >> "$LOG" 2>&1
) &

say "start: $BRANCH, model $MODEL, session $SESSION, wrap $WRAP, stop $STOP"
turn=0
while [ "$(date +%s)" -lt "$STOP_TS" ] && [ ! -f logs/agent.done ]; do
    turn=$(( turn + 1 ))
    if [ "$turn" -eq 1 ] && [ -n "${FIRST_MSG:-}" ]; then
        prompt="$FIRST_MSG"
    elif [ "$turn" -eq 1 ]; then
        prompt="$(cat "$PROMPT_FILE")

It is $(date +%H:%M) now. Start."
    else
        prompt="Continue your task on branch $BRANCH (your full brief is the first message of this session; check git log and $REPORT for progress). It is $(date +%H:%M). GPU runs stop $WRAP, report by $REPORT_BY. If you are waiting on a Modal job, check its log now, then keep working."
    fi
    say "turn $turn"
    started=$(date +%s)
    opencode run --auto -m "$MODEL" -s "$SESSION" "$prompt" >> "$LOG" 2>&1
    status=$?
    took=$(( $(date +%s) - started ))
    say "turn $turn ended: exit $status after ${took}s"
    [ -f logs/agent.done ] && break
    if [ "$took" -lt 60 ]; then sleep 60; else sleep 10; fi
done
say "done: $( [ -f logs/agent.done ] && echo 'agent finished' || echo 'stop time reached' )"
