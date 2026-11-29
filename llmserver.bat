@echo off
cd /d "%~dp0"

rem Config file to load. To run the older Bonsai 2 model, change this one line
rem to server.v1.json (that profile is kept next to this script).
set "CONFIG=llmserver.json"
rem PY: full path if 'python' is not on PATH
set "PY=python"

title llama-server %CONFIG%
"%PY%" "%~dp0run_server.py" %CONFIG%
pause
