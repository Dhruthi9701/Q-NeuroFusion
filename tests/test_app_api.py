"""Integration tests for the Assistive Cognitive Triage Flask API (`app/server.py`)."""

from __future__ import annotations

from pathlib import Path
import pytest

from app.server import BUNDLE_PATH, app


