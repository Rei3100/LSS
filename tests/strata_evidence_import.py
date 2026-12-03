"""Load historical Strata scripts without changing later test imports."""

import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

from scripts.dev_state import dev_evidence_root


def load_strata_evidence(name):
    path = (dev_evidence_root() / 'release-evidence/strata-matrix-20261029' / f'{name}.py').resolve()
    spec = importlib.util.spec_from_file_location(f'strata_evidence_{name}', path)
    module = importlib.util.module_from_spec(spec)
    evidence_scripts = path.parent
    historical_scripts = (path.parents[2] / 'scripts').resolve()
    worktree_scripts = Path(__file__).resolve().parents[1] / 'scripts'
    loaded_before = set(sys.modules)
    with patch.object(sys, 'path', sys.path.copy()):
        try:
            spec.loader.exec_module(module)
        finally:
            for imported in sys.modules.keys() - loaded_before:
                source = getattr(sys.modules[imported], '__file__', None)
                if source:
                    source = Path(source).resolve()
                    if (source.is_relative_to(evidence_scripts)
                            or (historical_scripts != worktree_scripts and source.is_relative_to(historical_scripts))):
                        del sys.modules[imported]
    return module
