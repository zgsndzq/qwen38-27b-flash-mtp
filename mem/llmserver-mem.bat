@echo off
rem Memory variant. The main model and profile are untouched; memory is a separate artifact.
rem This folder is optional: the normal launcher never touches it.
cd /d "%~dp0.."
set "LLAMA_MEMORY=1"
python "%~dp0..\launcher\run_server.py" "%~dp0server.mem.json"
pause
