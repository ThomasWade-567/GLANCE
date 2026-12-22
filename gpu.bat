@echo off
rem Run GLANCE's small vision models on the GPU (NVIDIA, AMD or Intel, through DirectML). Close GLANCE first.
rem It swaps the onnxruntime package in .venv for its GPU build; both can't be installed together.
rem Back to CPU:  gpu.bat off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [GLANCE] Run start.bat once first.
    goto end
)
if /i "%~1"=="off" goto off

".venv\Scripts\python.exe" -m pip download --no-deps -q -d ".venv\gpu-download" onnxruntime-directml==1.24.4
if errorlevel 1 (
    echo [GLANCE] Download failed, nothing was changed.
    goto end
)
".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime onnxruntime-directml
".venv\Scripts\python.exe" -m pip install --no-deps --no-index --find-links ".venv\gpu-download" onnxruntime-directml==1.24.4
if errorlevel 1 (
    echo [GLANCE] Installing the GPU build failed, going back to the CPU build.
    goto off
)
echo gpu> ".venv\glance-gpu.txt"
echo [GLANCE] Done: small models now use the GPU.
goto end

:off
".venv\Scripts\python.exe" -m pip uninstall -y onnxruntime-directml
".venv\Scripts\python.exe" -m pip install onnxruntime
if exist ".venv\glance-gpu.txt" del ".venv\glance-gpu.txt"
echo [GLANCE] Small models use the CPU.

:end
if not "%~1"=="nopause" pause
