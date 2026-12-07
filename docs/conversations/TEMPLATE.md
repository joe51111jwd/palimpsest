# Conversation entry template

Copy this file to `docs/conversations/YYYY-MM-DD-<agent>-<short-topic>.md` (for example `2026-12-07-claude-code-checkout-redesign.md`). One file per chat session, so nothing ever collides. Delete this instruction block and every `<!-- ... -->` hint in your copy. Keep the section headings.

**How to write it**
- Detailed, but summarized. This is not a raw transcript. Aim for roughly 40 to 150 lines. A future bot that was not in the chat must be able to understand what James meant, what he was pointing at, and what was decided.
- Quote James's important wording verbatim, in quotes. Keep his typos only where the exact wording matters. Paraphrase the rest.
- Explain every reference. If he said "the thing from yesterday", write down what that is (link, file, PR, repo, product, person, earlier chat).
- Never write secrets. If James pasted a key, token, password, or private URL, write `[REDACTED: what it was]`. No real personal data of other people.
- No em dashes or en dashes in anything you write for James. Use commas, periods, colons, or a plain hyphen.
- If the same chat continues later, update the same file and add a line under "Update log" instead of making a new file.
- Add one line to the top of the list in `CONVERSATIONS.md` (newest first) in the same commit.

---

# <Short topic title>

## Header
- Date and time: YYYY-MM-DD HH:MM-HH:MM America/New_York (start and end if known)
- Agent: <name and tool, for example "Claude Code", "Cursor agent", "Grok Bot", "Codex">
- Session or chat link: <URL, session id, or "none available">
- Related PRs, issues, commits: <links or "none">
- Board cards touched: <T-NNN or "none">
- Status when this was written: <ongoing | finished | handed off>

## What James asked
<!-- A short narrative of the request(s) in order. Quote his key wording verbatim. -->
1. <The first ask, in plain words.> He said: "<verbatim quote>".
2. <Follow-ups, changes of mind, corrections.>

## What James referred to
<!-- Everything he pointed at. One bullet each, with enough detail that a bot that was not there can find it and understand it. -->
- **Links:** <URL> : <what it is and why he mentioned it>
- **Files and code:** `<path>` : <what he meant by it>
- **Repos and projects:** `<owner/repo>` : <what it is, how it relates>
- **People and companies:** <name> : <who they are to James, what he wanted done about them>
- **Products, tools, accounts:** <name> : <context>
- **Earlier conversations:** <date or entry file> : <what was said there that matters now>
- **Screenshots, images, attachments:** <what each showed, in words, since the bot cannot see them>

## Decisions and preferences stated
<!-- Anything James decided, preferred, or corrected. Mark corrections clearly. Copy lasting ones into DECISIONS.md. -->
- Decision: <what>. Reason: <why, in his words if he gave one>.
- Preference: <what he likes or wants every time>.
- Correction: he said "<verbatim>", which replaces <the earlier assumption>.

## What was done
<!-- Facts only. Commits, PRs, files, commands, deploys. -->
- <Commit or PR link>: <what it did>
- `<path>`: <what changed and why>
- Not done on purpose: <anything skipped, and why>

## Open questions and next steps
<!-- What the next bot must pick up. Reference chat ids (M-NNNN) and board cards (T-NNN). -->
- [ ] Question for James: <question>. Blocks: <what>.
- [ ] Next step: <single most useful action>.

## Glossary of James's shorthand
<!-- Words, nicknames, abbreviations he used, and what he meant. Write "none" if there were none. -->
- "<term>": <meaning>

## Update log
<!-- Only if this chat continued later. One line per update: date, what was added. -->
- none
