#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path


def percentile(sorted_vals: list[int], pct: float) -> float:
    if not sorted_vals:
        return math.nan
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def long_turn_leads(played: list[dict], stale: list[dict], unclear: list[dict]) -> list[int]:
    """For each long turn (one with mid-turn commits), how far ahead of the speaker
    finishing the first English audio started (ms; positive = during the turn).

    A turn is a run of mid-turn phrases closed by a non-mid-turn phrase or an
    unclear marker; its end is that closing item's source end. Turns where no
    audio played at all are reported as None (they failed the check)."""
    items = []
    for e in played:
        items.append((e["seq_id"], e["mid_turn"], e["source_phrase_end_ms"], e["playback_onset_ms"]))
    for e in stale:
        items.append((e["seq_id"], e["mid_turn"], e["source_phrase_end_ms"], None))
    for e in unclear:
        items.append((e["seq_id"], False, e["segment_end_ms"], None))
    items.sort()

    leads = []
    onsets: list[int] = []
    in_long_turn = False
    for _seq, mid_turn, end_ms, onset in items:
        if onset is not None:
            onsets.append(onset)
        if mid_turn:
            in_long_turn = True
            continue
        if in_long_turn:
            leads.append(end_ms - min(onsets) if onsets else None)
        onsets = []
        in_long_turn = False
    return leads


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Live Translator numeric-only JSONL telemetry.")
    parser.add_argument("jsonl", type=Path, help="Path to numeric JSONL metrics file.")
    parser.add_argument("--device", default="unknown-device", help="Device label for the report.")
    parser.add_argument("--setting", default="quiet-room", help="Room condition (e.g. quiet-room, busy-cafe).")
    parser.add_argument("--target-median-ms", type=int, default=1000, help="SPEC.md median target (ms).")
    parser.add_argument(
        "--expected-phrases",
        type=int,
        default=None,
        help="Optional ground-truth phrase count from controlled fixture to include uncaptured misses in coverage.",
    )
    args = parser.parse_args()

    events = []
    with open(args.jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))

    played = [e for e in events if e.get("event") == "phrase_played"]
    stale = [e for e in events if e.get("event") == "stale_audio_dropped"]
    unclear = [e for e in events if e.get("event") == "unclear_speech_marked"]

    latencies = sorted(int(e["end_to_onset_ms"]) for e in played)
    asr_to_mt = sorted(int(e["asr_to_mt_ms"]) for e in played)
    mt_to_tts = sorted(int(e["mt_to_tts_ms"]) for e in played)
    tts_to_onset = sorted(int(e["tts_to_onset_ms"]) for e in played)

    mid_turn_count = sum(1 for e in played if e.get("mid_turn"))
    overlap_count = sum(1 for v in latencies if v < 0)
    slow_over_1000 = sum(1 for v in latencies if v > 1000)
    slow_over_1500 = sum(1 for v in latencies if v > 1500)

    total_observed = len(played) + len(stale) + len(unclear)
    silent_misses = 0
    if args.expected_phrases is not None:
        silent_misses = max(0, args.expected_phrases - total_observed)
        denom = max(args.expected_phrases, total_observed, 1)
    else:
        denom = max(total_observed, 1)

    spoken_cov = (len(played) / denom) * 100.0
    caption_cov = ((len(played) + len(stale)) / denom) * 100.0
    total_missed = len(unclear) + silent_misses

    print(f"=== Live Translator Timing & Coverage Report ===")
    print(f"Device:   {args.device}")
    print(f"Setting:  {args.setting}")
    print(f"Log file: {args.jsonl}")
    print()

    if not latencies:
        print("RESULT: FAIL (no audible English phrases were played; incomplete session does not pass)")
        print(f"Stale drops: {len(stale)} | Unclear markers: {len(unclear)} | Silent misses: {silent_misses}")
        return 1

    median_ms = statistics.median(latencies)
    p90_ms = percentile(latencies, 90)
    p95_ms = percentile(latencies, 95)

    print("End-to-End Signed Timing (source phrase end -> actual English audio onset):")
    print(f"  Spoken phrases:    {len(played)} (mid-turn starts: {mid_turn_count}, true overlap <0ms: {overlap_count})")
    print(f"  Min / Median:      {latencies[0]} ms / {median_ms:.1f} ms  (target <= {args.target_median_ms} ms)")
    print(f"  p90 / p95 / Max:   {p90_ms:.1f} ms / {p95_ms:.1f} ms / {latencies[-1]} ms")
    print(f"  Slow cases:        >1000ms: {slow_over_1000} | >1500ms: {slow_over_1500}")
    print()
    print("Pipeline Stage Medians (stall localization):")
    print(f"  ASR commit -> MT done:     {statistics.median(asr_to_mt):.1f} ms")
    print(f"  MT done    -> TTS done:    {statistics.median(mt_to_tts):.1f} ms")
    print(f"  TTS done   -> Audio onset: {statistics.median(tts_to_onset):.1f} ms")
    print()
    print("Coverage, Drops & Misses (reported alongside timing):")
    print(f"  Audible speech coverage:   {len(played)}/{denom} ({spoken_cov:.1f}%)")
    print(f"  Caption coverage (spoken+stale): {len(played) + len(stale)}/{denom} ({caption_cov:.1f}%)")
    print(f"  Stale audio drops:         {len(stale)} (retained as scrollback text only)")
    print(f"  Unclear/suppressed speech: {len(unclear)} (visual marker only, no spoken warning)")
    if args.expected_phrases is not None:
        print(f"  Silent uncaptured misses:  {silent_misses} (total missed: {total_missed})")
    print()

    leads = long_turn_leads(played, stale, unclear)
    if leads:
        early = sum(1 for v in leads if v is not None and v > 0)
        shown = ", ".join("none played" if v is None else f"{v:+d} ms" for v in leads)
        print("Longer Turns (English audio starts before the speaker finishes?):")
        print(f"  Long turns:        {len(leads)} | started during the turn: {early}/{len(leads)}")
        print(f"  Lead per turn:     {shown}  (turn end minus first English onset)")
    else:
        print("Longer Turns: none observed (no mid-turn commits) — this check needs longer turns")
    print()

    target_met = median_ms <= args.target_median_ms
    verdict = "TARGET MET (timing)" if target_met else "TARGET MISSED (timing)"
    print(f"VERDICT: {verdict} — median {median_ms:.1f} ms vs <= {args.target_median_ms} ms")
    return 0 if target_met else 2


if __name__ == "__main__":
    raise SystemExit(main())
