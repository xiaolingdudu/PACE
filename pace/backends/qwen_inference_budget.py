"""Shared image and generation budget for Qwen-family backends."""

import os

QWEN_MIN_PIXELS = 16 * 28 * 28
QWEN_MAX_PIXELS = int(os.environ.get("PACE_QWEN_MAX_PIXELS", "4800000"))
QWEN_MAX_NEW_TOKENS = 256
