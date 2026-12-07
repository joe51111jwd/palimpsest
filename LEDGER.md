# LEDGER

Append-only session log. This is the project's memory.

**Rules**
- Add a new entry at the **bottom** at the end of every session. Newest last.
- Never edit, reorder, or delete an old entry. If an old entry was wrong, add a new entry that corrects it and references the old one by number.
- One entry per session. Be specific: file paths, command names, error messages. No vague summaries.
- Never put secrets or real personal data here.

## Entry template (copy this, do not edit this block)

```
### Entry NNN
- Date: YYYY-MM-DD HH:MM TZ
- Agent: tool and name (for example "Claude Code", "Cursor agent", "Codex")
- Goal: one line, plus board card IDs
- What changed:
  - path/to/file: what and why
- Decisions (and why):
  - decision, reason, alternatives rejected (also add to DECISIONS.md if lasting)
- Problems:
  - what went wrong, what you tried, current state (or "none")
- Brief conflicts or change requests: none, or reference to BRIEF_CHANGES.md item
- Next step: the single most useful thing the next session should do
```

## Entries

### Entry 001
- Date: 2026-12-05 00:35 ET
- Agent: Grok Bot
- Goal: Bootstrap agent framework
- What changed:
  - Framework docs added (AGENTS.md, HANDOFF.md, LEDGER.md, CHECKLIST.md, RULES.md, BOARD.md, PLAN.md, PROJECT_BRIEF.md, DECISIONS.md, BRIEF_CHANGES.md, CHAT.md).
- Decisions (and why):
  - none yet
- Problems:
  - none
- Brief conflicts or change requests: none
- Next step: James reviews this change, runs the first-run bootstrap in AGENTS.md, and locks the brief.

### Entry 002
- Date: 2026-12-07 01:19 ET
- Agent: Grok Bot
- Goal: Add conversation log to the agent framework
- What changed:
  - CONVERSATIONS.md and docs/conversations/TEMPLATE.md added; AGENTS.md, CHECKLIST.md, RULES.md (36 to 42), HANDOFF.md, FRAMEWORK.md, pointer files, PR template, and CI hint updated where they were framework files.
- Decisions (and why):
  - James asked that every agent write a detailed summary of its chats with him so other bots can read them. See docs/conversations/ in the template repo.
- Problems:
  - none
- Brief conflicts or change requests: none
- Next step: James reviews and merges this PR when ready.
