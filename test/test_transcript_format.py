"""
Unit tests for lib/transcript_format.py (periodic timestamp markers, issue #40).

No model is needed: builders only read segment.start / segment.text and info.duration.

    poetry install --no-root
    poetry run pip install pytest
    poetry run pytest test/test_transcript_format.py
"""

import sys
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
import transcript_format  # noqa: E402

Seg = namedtuple("Seg", ["id", "start", "end", "text"])
Info = namedtuple("Info", ["duration"])


def segs(*starts):
    return [Seg(i, s, s + 1.0, f" text{i}") for i, s in enumerate(starts)]


def info(duration=3600.0):
    return Info(duration)


def test_markers_at_interval_boundaries():
    out = transcript_format.build_transcript_text_timestamps(
        segs(0.0, 60.0, 299.9, 300.0, 301.0, 599.9, 600.5), info(), lambda f: None, 300
    )
    assert out == (
        "[00:00:00] text0 text1 text2"
        "\n[00:05:00] text3 text4 text5"
        "\n[00:10:00] text6"
    )


def test_marker_on_segment_start_not_end():
    # a segment straddling the boundary still attaches to the earlier window
    out = transcript_format.build_transcript_text_timestamps(
        segs(250.0, 310.0), info(), lambda f: None, 300
    )
    assert out == "[00:00:00] text0\n[00:05:00] text1"


def test_silence_gaps_emit_single_marker():
    # nothing between 60s and 1300s: jump straight to the containing boundary
    out = transcript_format.build_transcript_text_timestamps(
        segs(60.0, 1300.0), info(), lambda f: None, 300
    )
    assert out == "[00:00:00] text0\n[00:20:00] text1"
    assert "[00:05:00]" not in out and "[00:15:00]" not in out


def test_hours_in_marker():
    out = transcript_format.build_transcript_text_timestamps(
        segs(0.5, 3661.0), info(7200.0), lambda f: None, 300
    )
    assert out == "[00:00:00] text0\n[01:00:00] text1"


def test_marker_hours_not_capped_at_24():
    out = transcript_format.build_transcript_text_timestamps(
        segs(0.0, 91800.0), info(100000.0), lambda f: None, 300
    )
    assert out == "[00:00:00] text0\n[25:30:00] text1"


def test_empty_segments():
    assert transcript_format.build_transcript_text_timestamps(
        [], info(), lambda f: None, 300
    ) == ""


def test_progress_reported_per_segment():
    seen = []
    transcript_format.build_transcript_text_timestamps(
        segs(0.0, 700.0), info(1400.0), seen.append, 300
    )
    assert seen == [0.0, 0.5]


class TestIntervalResolution:
    def test_env_disabled_no_format(self, monkeypatch):
        monkeypatch.setattr(transcript_format, "TIMESTAMP_INTERVAL_S", 0)
        assert transcript_format.timestamp_interval_for({"input": None}) == 0
        assert transcript_format.timestamp_interval_for({"format": "auto"}) == 0

    def test_env_enabled_no_format(self, monkeypatch):
        monkeypatch.setattr(transcript_format, "TIMESTAMP_INTERVAL_S", 120)
        assert transcript_format.timestamp_interval_for({}) == 120
        assert transcript_format.timestamp_interval_for({"format": "auto"}) == 120

    def test_explicit_timestamps_with_env(self, monkeypatch):
        monkeypatch.setattr(transcript_format, "TIMESTAMP_INTERVAL_S", 120)
        assert transcript_format.timestamp_interval_for({"format": "timestamps"}) == 120

    def test_explicit_timestamps_env_unset_uses_default(self, monkeypatch):
        monkeypatch.setattr(transcript_format, "TIMESTAMP_INTERVAL_S", 0)
        assert transcript_format.timestamp_interval_for({"format": "timestamps"}) == \
            transcript_format.DEFAULT_INTERVAL_S

    def test_explicit_plain_overrides_env(self, monkeypatch):
        monkeypatch.setattr(transcript_format, "TIMESTAMP_INTERVAL_S", 300)
        assert transcript_format.timestamp_interval_for({"format": "plain"}) == 0

    def test_none_input(self, monkeypatch):
        monkeypatch.setattr(transcript_format, "TIMESTAMP_INTERVAL_S", 60)
        assert transcript_format.timestamp_interval_for(None) == 60


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
