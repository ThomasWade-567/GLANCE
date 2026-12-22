@echo off
rem Ask the running GLANCE what is on screen, e.g.  ask.bat what am I doing
rem Needs builtin:scene turned on in glance-config.json, and GLANCE running (start.bat).
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m glance ask %*
