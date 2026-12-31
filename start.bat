@echo off
rem GLANCE one-click start: double-click this file.
rem First run: creates the .venv folder and installs dependencies (needs internet).
rem Later runs start right away.
rem It opens the GLANCE window. To see the live text in this black window instead:  start.bat --console
rem Other options also run in the black window, e.g.  start.bat --pick
cd /d "%~dp0"
rem gui.bat is only kept for old shortcuts and for updating from 0.6.0; hide it, so there is one file to start.
if exist gui.bat attrib +h gui.bat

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

rem Double-clicked (or "gui", from the old gui.bat): open the window without this black one.
if "%~1"=="" goto gui
if /i "%~1"=="gui" goto gui
rem "record" records test clips for eval\ (see record.bat).
if /i "%~1"=="record" (
    ".venv\Scripts\python.exe" -m eval.record
    goto end
)
:run
".venv\Scripts\python.exe" -m glance %*
rem 75 = GLANCE hit an error it can't fix while running (or the monitors changed): start it again.
if not %errorlevel%==75 goto end
echo [GLANCE] Starting again in 5 seconds, press Ctrl+C to stop ...
timeout /t 5 /nobreak >nul
goto run

:gui
start "" ".venv\Scripts\pythonw.exe" -m glance gui
exit /b

:end
echo.
pause
