"""
Periodic timestamp markers in the plain-text transcript (nextcloud/stt_whisper2#40).

The plain transcript is segment text concatenated with no time information,
which makes long recordings (e.g. Talk calls) hard to navigate. When enabled,
this inserts a `[HH:MM:SS]` marker line before the first segment that starts
at or after each interval boundary, e.g. with the default 300 s:

    [00:00:00] Welcome everyone, let's start.
    [00:05:00] So, on the budget side…
    [00:20:00] One last point before we close.

Silence gaps are skipped silently: a segment starting at 21 min emits
`[00:20:00]`, not a stack of empty interval markers.

Enabled either per request (provider input `format=timestamps`) or globally
for plain transcripts via the container env `STT_WHISPER2_TIMESTAMP_INTERVAL_S`
(0 = disabled, default). When a request asks for timestamps and the env var
is unset, DEFAULT_INTERVAL_S applies.
"""

import os
from math import floor

DEFAULT_INTERVAL_S = 300

try:
    TIMESTAMP_INTERVAL_S = int(os.environ.get("STT_WHISPER2_TIMESTAMP_INTERVAL_S", "0"))
except ValueError:
    raise Exception("Failed to parse STT_WHISPER2_TIMESTAMP_INTERVAL_S. Must be a valid number")


def format_marker(seconds: float) -> str:
    # hours are not capped at 24: recordings can run past a day
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"


def timestamp_interval_for(task_input: dict) -> int:
    """Resolve the effective marker interval in seconds, 0 = disabled.

    `format` is an optional provider input: "timestamps" forces markers on,
    "plain" forces them off, anything else (incl. "auto"/absent) follows the env.
    """
    fmt = (task_input or {}).get("format")
    if fmt == "timestamps":
        return TIMESTAMP_INTERVAL_S or DEFAULT_INTERVAL_S
    if fmt == "plain":
        return 0
    return TIMESTAMP_INTERVAL_S


def build_transcript_text_timestamps(segments, info, report_progress, interval_s: int) -> str:
    transcript = ''
    last_mark = -1
    for segment in segments:
        mark = floor(segment.start / interval_s) * interval_s
        if mark > last_mark:
            transcript += ('\n' if transcript else '') + format_marker(mark)
            last_mark = mark
        transcript += segment.text
        report_progress(segment.start / info.duration)

    return transcript
