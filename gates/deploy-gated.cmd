@echo off
setlocal DisableDelayedExpansion
"__DEVENV_GATE_PYTHON__" -I -B "%~dp0deploy_gated.py" --installed %*
exit /b %errorlevel%
