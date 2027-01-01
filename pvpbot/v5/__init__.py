"""Retained static frame-table helpers; the training and motor code was deleted."""

from .frame_data import (
    GAME_FRAME_RATE_HZ,
    GAME_RENDER_RATE_HZ,
    TAE_FRAME_RATE_HZ,
    AnimationFrameData,
    AnimationIdentity,
    FrameDataCatalog,
    FrameInterval,
)

__all__ = [
    "GAME_FRAME_RATE_HZ",
    "GAME_RENDER_RATE_HZ",
    "TAE_FRAME_RATE_HZ",
    "AnimationFrameData",
    "AnimationIdentity",
    "FrameDataCatalog",
    "FrameInterval",
]
