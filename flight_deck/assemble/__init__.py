"""Joins a finished Santa Flight film (silent clips + optional
music -> one MP4 in output/). Standard library at import; ffmpeg runs only
inside :func:`mux_film`."""
from .mux import AssembleError, mux_film

__all__ = ["mux_film", "AssembleError"]
