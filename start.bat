@echo off
rem GLANCE one-click start: double-click this file.
rem First run: creates the .venv folder and installs dependencies (needs internet).
rem Later runs start right away. Options are passed through, e.g.  start.bat --pick
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto install

echo [GLANCE] First run: creating the Python environment in .venv ...
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m venv .venv
) else (
    python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo [GLANCE] Could not create .venv. Is Python installed, with "Add python.exe to PATH" ticked?
    echo [GLANCE] See docs\install-windows.md
    goto end
)

:install
rem Install dependencies only when requirements.txt changed since the last install.
fc /b requirements.txt ".venv\glance-installed.txt" >nul 2>nul
if errorlevel 1 (
    echo [GLANCE] Installing dependencies, this takes a few minutes the first time ...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [GLANCE] Installing dependencies failed. Check your internet connection and try again.
        goto end
    )
    rem gpu.bat was used before: requirements.txt just put the CPU runtime back, switch to the GPU one again.
    if exist ".venv\glance-gpu.txt" call "%~dp0gpu.bat" nopause
    copy /y requirements.txt ".venv\glance-installed.txt" >nul
)

rem "gui" opens the window without this black one.
if /i "%~1"=="gui" (
    start "" ".venv\Scripts\pythonw.exe" -m glance gui
    exit /b
)
".venv\Scripts\python.exe" -m glance %*

:end
echo.
pause
