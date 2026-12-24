# Copied from ComfyUI-OldTimeRadio nodes/_otr_video_engines/_tmp.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for Santa Flight: the temp folder is flight_deck.paths.sub_dir("tmp") (the Santa Flight state dir), not OTR's episode tree; no test-mode fallback.
"""Temp allocator for video-engine intermediates.

Every engine intermediate .mp4 lands under the Santa Flight state folder
(``flight_deck.paths.sub_dir("tmp")``) -- never the system temp dir and never
ComfyUI's output/ -- so pack state stays in one place. Stdlib only at module
scope; the paths import is lazy.
"""
from __future__ import annotations

import os
import tempfile


def _in_tree_tmp_dir() -> str:
    """The Santa Flight state ``tmp`` folder (created)."""
    from .. import paths as own_paths
    return str(own_paths.sub_dir("tmp"))


def otr_engine_tmp_mp4(prefix: str) -> str:
    """Reserve a unique ``.mp4`` path under the Santa Flight tmp folder."""
    return otr_engine_tmp_path(prefix, ".mp4")


def otr_engine_tmp_path(prefix: str, suffix: str = ".mp4") -> str:
    """Reserve a unique path and return it. The path does NOT exist on return;
    the caller's encoder creates it."""
    d = _in_tree_tmp_dir()
    # mkstemp reserves a unique name atomically; unlink so we hand back a
    # non-existent path (the legacy mktemp contract) and no 0-byte .mp4 lingers
    # if a writer fails before its first frame.
    fd, path = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=d)
    os.close(fd)
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    return path
