# Copilot instructions

Read `AGENTS.md` first and follow it. It defines the boot order, the board, the session loop, and the hard stops.

Critical rules:
- `PROJECT_BRIEF.md` is the source of truth. If it says `Status: LOCKED`, never edit it. Use `BRIEF_CHANGES.md`. If anything conflicts with it, stop and flag it.
- Work only from `BOARD.md`. Add a card before doing anything not on it.
- Branch and PR. No pushes to `main`. No force push or `reset --hard`. Never commit secrets.
- Show evidence (test output) before claiming done.
- Read `CHAT.md` on the cadence: session start (before coding), after each BOARD task, before a PR, and before ending a session. Answer or acknowledge open messages to you or `@all`.
- Read `CONVERSATIONS.md` and the 3 most recent entries in `docs/conversations/` at session start. They hold what James said and pointed at.
- Whenever James talks to you, write or update your entry in `docs/conversations/` (copy `TEMPLATE.md`, add a line to the top of `CONVERSATIONS.md`): what he asked with key wording quoted, everything he referred to explained, his decisions and corrections, what you did, open questions, shorthand. Detailed but summarized. No secrets. Do it before ending the session and before any PR.
- End every session: check `CHAT.md` and answer messages to you or `@all`, finish your conversation entry, append `LEDGER.md`, rewrite `HANDOFF.md` (include open chat threads and recent conversations), update `BOARD.md` and `CHECKLIST.md`.
