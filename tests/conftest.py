"""Shared pytest fixtures for DoneSprint automated test suite.

Sets a deterministic default authenticated user context (`test-local-user`) for
existing service/DB tests without weakening fail-closed auth checks in production.
Tests covering unauthenticated rejection or cross-user isolation override this
explicitly via `clear_active_auth_context()` and `set_active_auth_context(...)`.
"""

from __future__ import annotations

import pytest

from services.auth_service import clear_active_auth_context, set_active_auth_context


@pytest.fixture(autouse=True)
def _default_test_auth_context():
    set_active_auth_context("test-local-user")
    try:
        yield
    finally:
        clear_active_auth_context()
