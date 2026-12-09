"""Pytest configuration for Ayara Agent Studio.

Resets mutable module-level state (notably the LLM router provider cooldown)
between tests so cooldown leakage cannot cause cross-test failures.
"""

from __future__ import annotations

import pytest

import core.brain_router as _brain_router


def pytest_configure(config):
    """Register the ``live`` marker so live-suite tests don't warn."""
    config.addinivalue_line("markers", "live: hits real LLM providers; may be skipped")


@pytest.fixture(autouse=True)
def _reset_brain_router_cooldown():
    """Clear LLM provider cooldown state before and after every test."""
    _brain_router.reset_cooldown()
    yield
    _brain_router.reset_cooldown()
