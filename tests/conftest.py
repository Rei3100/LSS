import os

import pytest


@pytest.fixture(autouse=True)
def _former_variable_names_only(monkeypatch):
    """Tests set and clear the former LSS_ names; inherited DEVENV_ copies would disagree.

    Development launchers give their children every environment variable under
    both names. A test that replaces only the former name would otherwise meet
    the parent's value under the new name and stop on the disagreement check.
    Tests of the new names set them explicitly after this runs.
    """
    for name in [name for name in os.environ if name.startswith("DEVENV_")]:
        monkeypatch.delenv(name, raising=False)
