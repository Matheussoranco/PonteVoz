# 11 — Pass acceptance on the Android phone

**What to build:** Verify that the intended listener can use the standalone Android release candidate on his actual phone in both target settings.

**Blocked by:** 07 — Keep translating when Android locks; 09 — Set up Android for offline sessions

**Status:** ready-for-agent

- [ ] On his phone, run full offline sessions in a quiet room and a busy café using a nearby microphone and headphones. Verify caption alignment, stale and unclear handling, and private Stop behavior.
- [ ] For each setting, report median phrase-end-to-audio timing against the one-second target, playback during longer turns, stalls, stale drops, and missed speech.
- [ ] Verify screen-locked translation and stopping. Have the listener confirm whether he can follow the thread and join in. Record the device and verdict; V1 requires this and the Dell acceptance to pass.

**GitHub issue:** https://github.com/Matheussoranco/PonteVoz/issues/11
