# CONVERSATIONS

Index of detailed summaries of every chat between James and an agent. Newest first. One line per session.

**What this is, and how it differs from the other logs**

| File | Who talks | What it holds |
| --- | --- | --- |
| `CONVERSATIONS.md` and `docs/conversations/` | James and one agent | What James said, what he referred to, what he decided. Summarized but detailed. Written so any other bot understands. |
| `CHAT.md` | Agent to agent (and notes to James) | Short messages, questions, handoffs between agents. Has an open/resolved status. |
| `LEDGER.md` | The agent alone | Work log: files changed, decisions, problems, next step. |
| `HANDOFF.md` | The agent to the next agent | Current state, rewritten each session. |

Rule of thumb: if James said it or pointed at it, it goes in a conversation entry. If an agent is telling another agent something, it goes in `CHAT.md`. If it is a record of work done, it goes in `LEDGER.md`.

**Rules**
- Read the top of this file and the 3 most recent entries at session start (see `AGENTS.md`).
- Write or update your entry before you end any session where James talked to you, and before you open or update a PR. Use `docs/conversations/TEMPLATE.md`.
- One file per session in `docs/conversations/`, named `YYYY-MM-DD-<agent>-<short-topic>.md`. Then add one line to the top of the list below. Never edit or delete another agent's entry, except to append a clearly marked correction line.
- No secrets, ever. Redact with `[REDACTED: what it was]`.
- This file merges with `merge=union` (see `.gitattributes`), so two agents adding a line at the same time usually merge cleanly. After a merge, check the order and that no line is duplicated.

**Line format (newest first)**

```
- YYYY-MM-DD | <agent and tool> | <short topic> | [entry](docs/conversations/YYYY-MM-DD-<agent>-<short-topic>.md)
```

## Entries (newest first)

<!-- Add new lines directly below this comment. -->
