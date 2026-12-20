# Live Translator V1 — Offline Brazilian Portuguese → English
*(Shipped as **PonteVoz**)*

Status: agreed product brief; feasibility and release acceptance not yet verified.

## Problem Statement

An English-speaking participant loses the thread when colleagues switch to Brazilian Portuguese during an in-person group conversation. A translation that arrives after the group has moved on may explain what was said, but it does not help him participate. He needs to follow the current discussion through English captions and headphone audio on either an entry-level Android phone or a basic Windows 11 PC, without internet access during the session or a recording left behind.

## Solution

Ship standalone Android and Windows 11 apps for one-way translation from spoken Brazilian Portuguese to English. Place the device near the group, start a session, and listen through headphones or an earbud. During longer turns, the app begins speaking English while the original speaker is still talking. It displays each committed English caption when its audio starts. If audio is too stale to play, the translation remains available as text in the current session. V1 must be useful in both a reasonably quiet room and a busy café with nearby speakers and occasional overlap.

## User Stories

1. As an English-speaking participant, I want Brazilian Portuguese translated into English, so that I can follow a group without asking everyone to switch languages.
2. As a participant, I want the English audio to begin during longer Portuguese turns, so that I can respond before the group moves on.
3. As a participant, I want the caption to appear when its English audio starts, so that I can glance down and read what I'm hearing.
4. As a participant, I want committed captions rather than constantly revised guesses, so that I can trust the line I'm reading to match what the app says.
5. As a headphone listener, I want overdue audio skipped rather than queued, so that I'm not listening to a previous topic while the group moves on.
6. As a participant, I want a skipped audio translation retained as text in conversational order, so that I can catch up without replaying it aloud.
7. As a participant, I want a brief visual marker when the app can't hear clearly, so that I can recognize a gap without a spoken warning interrupting me.
8. As a participant in a quiet room, I want to follow nearby colleagues despite occasional interruptions, so that I can join an ordinary group conversation.
9. As a participant in a busy café, I want both captions and audio to remain useful despite background chatter and occasional overlap, so that I can participate outside a quiet room.
10. As an Android user, I want my phone to handle the full session on its own, so that I don't have to bring my PC.
11. As a Windows user, I want my Windows 11 PC to handle the full session on its own without a discrete GPU, so that I don't need a phone or upgraded hardware.
12. As a first-time user, I want setup to tell me when the required models are ready, so that I know when I can go offline.
13. As an offline user, I want to start a fresh session and use both outputs without internet access after setup, so that an unreliable network cannot interrupt the translation.
14. As an Android headphone listener, I want translation to continue when I lock the screen, so that I don't have to keep the display on.
15. As a participant, I want a visible session indicator and an easy way to stop, so that I know when the app is listening and can end it.
16. As a participant, I want to scroll back during the session, so that I can check a recent line I missed.
17. As a participant, I want Stop to clear the session and leave no recording or transcript by default, so that others' speech is not retained.
18. As the project owner, I want latency, stalls, and skipped output measured together, so that fast translations on easy phrases cannot conceal failure on the rest.
19. As the intended user, I want to test the apps on my own devices in real conversations, so that the release reflects whether I can actually follow and contribute.

## Implementation Decisions

- **Prototype before polishing.** Build an instrumented microphone-to-English-captions-and-headphones prototype on both platforms. Time capture, translation, and playback sufficiently to localize stalls. Measure representative low-end hardware early; choose models, runtime, and implementation language from those measurements. No model, runtime, or language is selected by this spec.
- **Standalone local execution.** After one-time model setup, each platform performs microphone capture, recognition/translation, speech generation, and rendering locally. Neither a companion device nor a cloud service is required. Setup may need internet and must clearly indicate offline readiness. Networkless installation is not required.
- **Streaming output.** Commit short English phrases without waiting for a complete sentence or speaker turn. Normally, the caption becomes visible at the start of its audio; do not show provisional text by default. When audio is stale, skip it and keep the caption in its original position in scrollback without presenting it as the current line. Do not play it later. The exact staleness cutoff is a prototype decision.
- **Unclear input.** Prefer skipping unreliable speech over voicing a guess. Show a brief marker such as “Couldn’t hear clearly,” with no spoken warning, and resume on the next usable phrase. Judge missing coverage alongside latency.
- **Session and I/O.** Use a device microphone placed near the speakers and headphone/earbud output. Start and stop sessions explicitly. Keep an active-session indicator and a stop control; maintain Android translation while the display is locked. On Stop, stop capture and playback, discard queued audio, and clear in-memory scrollback.
- **Data handling.** Do not persist recordings or transcripts by default; no export or post-session history in V1. Prototype timing instrumentation should not require storing session speech or text.

## Testing Decisions

- **Test seam:** Use the whole session at its public boundary: controlled microphone input where repeatability matters, and the real microphone and headphones for device acceptance. Observe captions, actual audible output, and Start/Stop behavior. Timing instrumentation is for diagnosis, not a substitute for the user-observable result. There is no existing test suite or prior art in this empty project.
- **End-to-end timing:** For each device and room condition, align short source phrases with the corresponding English playback onset and measure from the end of the source phrase. Target a median of **one second or less** per device and setting; this is not a hard deadline for each phrase. If playback begins before the source phrase ends, retain the signed timing so true overlap is visible. Separately check that English audio starts before the speaker finishes on longer turns. Report slow cases, audio skipped as stale, and speech missed or suppressed alongside the median. Include missed phrases in coverage reporting rather than silently excluding them from evaluation because no onset exists.
- **Real conversations:** Test in a quiet room and a busy café, with nearby speakers and occasional interruptions or overlap. In both, the intended listener must find captions and audio useful enough to follow the main thread and join in before the conversation moves on, without repeatedly asking for recaps. Check behavior in louder settings if useful, but do not make them V1 gates.
- **External behavior:** Verify caption/playback alignment; stale audio is never replayed but its text stays in order; an unclear segment gets a visual marker and translation resumes; Android keeps translating with its display locked and can be stopped. Verify Stop clears scrollback and ends capture and playback, and a fresh session does not restore the preceding one.
- **Offline and persistence:** After model setup, cold-launch each app with networking disabled and exercise live capture, captions, and audible speech. Run each device without the other. Inspect app-created persistent state after a session for recordings or transcripts; do not confuse installed model artifacts with session data.
- **Release gate:** Test representative devices during prototyping, but verify all required behavior on the friend's actual Android phone and Dell PC before calling it V1. If performance falls short, try a lighter local setup and retest usefulness. Do not release a captions-only or end-of-turn-audio fallback as fulfillment of this spec.

## Out of Scope

- English → Portuguese translation or two-way conversation mode.
- Online meeting/system-audio capture and prerecorded audio translation.
- Loudspeaker playback during microphone capture.
- Reliable translation in loud bars, over loud music, or through sustained simultaneous speech; pocket or distant-microphone operation is not a V1 requirement.
- Verbatim recovery of every speaker, aside, name, or detail; durable transcripts, recordings, history, or export.
- Cloud-assisted translation or a requirement for fully offline installation.

## Further Notes

- The phone is an entry-level Android device; exact model and specs are unknown. The PC is a basic Dell running Windows 11 with no discrete GPU; exact CPU and RAM are unknown. Do not invent minimum hardware requirements; get device details and use measurements to establish compatibility.
- The prototype still needs to establish a repeatable test protocol: representative group size and placement, source-phrase boundaries, staleness cutoff, reporting of slow cases and misses, and session duration sufficient to judge sustained operation. These are not negotiated numeric limits beyond the one-second median target. Evaluate the listener's ability to participate alongside the timing data.
- This spec defines acceptance, not a claim that the hardware can meet it. The first milestone is the instrumented feasibility prototype; polished apps come after evidence that the core experience is viable.
