# Overnight run (Fri 5 Dec, ~01:00 → ~07:00)

You are working alone while the team sleeps. Submission is Sat 5 Dec 16:00. Read `AGENTS.md` (fast loop, rules) and
`docs/PRD.md` (what we want at the end) first. Nobody will answer questions tonight: decide, write down what you
chose, and keep going.

## State at hand-over

- `main` is pushed at `c07c91d`. Branch work tonight goes on a local branch `overnight` (pushing is blocked).
- `results/latest.json` (uncommitted) = the full T4 run, merged from all 14 shards:
  group `20261204T235401_T4_t4_full`, file `results/*_Tesla-T4_t4_sharded14.json`.
  The weights mask windows show only R=1 and R=16, so the weights mask shards may be incomplete. Check.
- A quick H100 sweep is on the Modal volume: group `20261204T235433_H100_h100_quick` (not pulled yet).
- No Modal jobs are running.

## Queue (in order; skip ahead only if blocked)

0. `git switch -c overnight`, commit the hand-over state (AGENTS.md, opencode.json, scripts/, docs/, merged T4 results).
1. **Check the full T4 result.** Look at `errors`, `skipped`, `y_matches_honest`, the drift check, and which
   (state, R) pairs are missing. Re-run missing or broken shards with `sweep --only <shard,...>`, then `pull` that
   group again. Commit.
2. **H100.** `pull --group 20261204T235433_H100_h100_quick`. If it looks sane, start the full H100 sweep (detached,
   see AGENTS.md), keep working on other items, and pull it when done. `pull` overwrites `results/latest.json`:
   afterwards copy the T4 merge back to `results/latest.json` (the front end shows T4 until the team decides).
   Budget: at most 2 full H100 sweeps tonight; T4 runs as needed.
3. **README** (PRD, "What I want at the end", point 4): what was measured, how, why the comparison is fair, the
   limits, both plots, and the headline answer. Every number comes from a file in `results/` (say which).
4. **Stronger cheaters.** The stronger the cheater, the more the result is worth (PRD). Try your best ideas. Check each
   with `quick` before any full run, then re-run only the affected shards with `--only`.
5. **Fairness review.** Read the harness and methods end to end, looking for anything that favours the honest prover
   or the cheaters unfairly. Fix what's real, note what isn't.

## Rules for tonight

- Follow `AGENTS.md`. Commit after each item (small commits, clear messages).
- Never push, never change repo visibility, never stop a Modal app you didn't start.
- Stuck on one thing for more than 30 minutes: write it in `docs/MORNING.md` and move on.
- Keep `docs/MORNING.md` up to date after every item, so it's useful even if you stop early: what ran (with result
  file names), what changed (commits), what's still open, and anything the team must decide.
- When the whole queue is done and MORNING.md is final, create the file `logs/overnight.done` to end the run.

## Update from Adrian (Sat 02:40): read this too

1. **Access check, first.** Check you have every access you need tonight: Modal (`modal app list`,
   `modal volume ls neumann-results`), git commits on `overnight`, the `.venv`. If anything fails or needs a login,
   key or permission, say so at once in a line starting `NEEDS ADRIAN:` and put it at the top of `docs/MORNING.md`.
2. **Modal:** run whatever helps. T4 freely; H100 within the budget above.
3. **Improve beyond the queue.** Keep thinking of improvements (stronger cheats, better measurement, clearer results,
   anything that makes the result more convincing to a VCF hardware engineer) and try them. Keep what is verified to
   work; log what didn't (and why) in `docs/MORNING.md`.
4. **Subagents are allowed** (the task tool) for parallel work: exploring, reviewing, independent experiments. Only
   one agent edits a given file at a time.
