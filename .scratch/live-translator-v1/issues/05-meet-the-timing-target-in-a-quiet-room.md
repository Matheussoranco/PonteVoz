# 05 — Meet the timing target in a quiet room

**What to build:** Make both prototypes fast enough in a quiet group setting to deliver English during longer turns and stay close to the current conversation.

**Blocked by:** 03 — Skip stale speech, keep its caption; 04 — Mark unclear speech and resume

**Status:** ready-for-agent

- [ ] On each representative device, measure short source-phrase end to actual English audio onset; aim for a median of one second or less and preserve signed offsets when English begins before the phrase ends.
- [ ] Verify separately that English audio starts before the original speaker finishes on longer turns. Use a repeatable phrase alignment and timing protocol.
- [ ] Report slow cases, stale audio drops, and missed or suppressed speech alongside timing by device. Report a failed target explicitly; do not count an incomplete or captions-only session as a pass.

**GitHub issue:** https://github.com/Matheussoranco/PonteVoz/issues/5
