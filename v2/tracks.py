"""Track policy for Crowd-v2.

Two tracks keep mixed training modes from being averaged as if they were the
same object:

- BASE: full-rank proposals against the flat base vector. Full backprop and
  full-parameter local training both live here.
- ADAPTER: low-rank proposals against a frozen base. ReLoRA lives here and is
  merged only at segment boundaries, or applied as a shared adapter.
"""
from __future__ import annotations

from enum import Enum


class Mode(str, Enum):
    BACKPROP = "backprop"
    LOCAL = "local"
    RELORA = "relora"


class Track(str, Enum):
    BASE = "base"
    ADAPTER = "adapter"


MODE_TRACK = {
    Mode.BACKPROP: Track.BASE,
    Mode.LOCAL: Track.BASE,
    Mode.RELORA: Track.ADAPTER,
}

TRACK_MODES = {
    Track.BASE: frozenset({Mode.BACKPROP, Mode.LOCAL}),
    Track.ADAPTER: frozenset({Mode.RELORA}),
}


class TrackError(ValueError):
    """A mode was submitted on a track that cannot hold it."""


def track_for_mode(mode: Mode | str) -> Track:
    try:
        return MODE_TRACK[Mode(mode)]
    except (ValueError, KeyError) as exc:
        raise TrackError(f"unknown mode {mode!r}") from exc


def validate_mode_track(mode: Mode | str, track: Track | str) -> tuple[Mode, Track]:
    try:
        m = Mode(mode)
        t = Track(track)
    except ValueError as exc:
        raise TrackError(f"unknown mode/track {mode!r}/{track!r}") from exc
    if m not in TRACK_MODES[t]:
        raise TrackError(f"mode {m.value!r} is not allowed on track {t.value!r}")
    expected = track_for_mode(m)
    if expected is not t:
        raise TrackError(f"mode {m.value!r} belongs to track {expected.value!r}, not {t.value!r}")
    return m, t


def is_full_rank(mode: Mode | str) -> bool:
    return track_for_mode(mode) is Track.BASE
