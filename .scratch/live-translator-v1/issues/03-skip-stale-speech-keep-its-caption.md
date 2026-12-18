# 03 — Skip stale speech, keep its caption

**What to build:** Keep the listener with the current topic when English playback falls behind, without losing the available caption.

**Blocked by:** 01 — Windows live session prototype; 02 — Android live session prototype

**Status:** ready-for-agent

- [ ] Induce backlog on both platforms and verify a translation deemed stale is never spoken, including after the queue catches up.
- [ ] The stale caption is retained in conversational order in the active scrollback without appearing as the current line; later usable speech and captions resume normally.
- [ ] Document the prototype staleness rule and count stale audio drops without retaining session content.

**GitHub issue:** https://github.com/Matheussoranco/PonteVoz/issues/3
