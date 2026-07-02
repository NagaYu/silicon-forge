"""Shared fixtures. All unit tests run against an isolated, temporary
SILICON_FORGE_HOME so nothing touches the developer's real ~/.silicon-forge."""

import pytest

from silicon_forge import store


@pytest.fixture(autouse=True)
def forge_home(tmp_path, monkeypatch):
    home = tmp_path / "forge-home"
    monkeypatch.setenv(store.FORGE_HOME_ENV, str(home))
    return home
