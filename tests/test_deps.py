"""Regression tests for runtime dependencies."""

import re
from importlib.metadata import version
from pathlib import Path


def test_edge_tts_uses_sec_ms_gec_v2():
    """Edge TTS rejects old Sec-MS-GEC v1 tokens with HTTP 4xx."""
    parts = [int(p) for p in version("edge-tts").split(".") if p.isdigit()]
    assert tuple(parts[:2]) >= (7, 3)


def test_edge_tts_minimum_is_pinned():
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'"edge-tts>=7\.3', text)
