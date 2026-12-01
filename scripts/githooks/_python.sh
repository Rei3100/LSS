# Select Python for the hook, including invocations from a linked worktree.
LSS_PY=${LSS_GUARD_PYTHON:-}
if [ -z "$LSS_PY" ]; then
    ROOT=$(git rev-parse --show-toplevel 2>/dev/null)
    if [ -n "$ROOT" ]; then
        for cand in "$ROOT/.venv/Scripts/python.exe" "$ROOT/.venv/bin/python"; do
            if [ -x "$cand" ]; then LSS_PY=$cand; break; fi
        done
    fi
fi
if [ -z "$LSS_PY" ]; then
    LSS_PY=$(command -v python3 || command -v python)
fi
if [ -z "$LSS_PY" ]; then
    echo "githook: no Python interpreter found; set LSS_GUARD_PYTHON" >&2
    exit 1
fi
