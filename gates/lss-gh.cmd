@echo off
setlocal
"__DEVENV_GATE_PYTHON__" -I -B "%~dp0gated_gh.py" --installed %*
exit /b %errorlevel%
