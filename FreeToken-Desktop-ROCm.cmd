@echo off
rem Launches the FreeToken desktop app using the ROCm fork's engine (RX 9070, gfx1201). Testing only.
set "REPO=E:\freetoken-rocm"
set "ROCM=%REPO%\.venv\Lib\site-packages\_rocm_sdk_core"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
set "HIP_PATH=%ROCM%"
set "ROCM_HOME=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "TVM_FFI_ROCM_ARCH_LIST=gfx1201"
set "PYTORCH_ROCM_ARCH=gfx1201"
set "TRITON_OVERRIDE_ARCH=gfx1201"
set "ROCM_SDK_TARGET_FAMILY=gfx1201"
set "HIP_DEVICE_LIB_PATH=%ROCM%\lib\llvm\amdgcn\bitcode"
set "TVM_FFI_CACHE_DIR=%REPO%\.tvm-ffi-cache"
set "PATH=%ROCM%\bin;%REPO%\.venv\Scripts;%PATH%"
set "CC=%ROCM%\lib\llvm\bin\clang-cl.exe"
set "FREETOKEN_FT_BIN=%REPO%\bin\ft.cmd"
powershell -NoProfile -ExecutionPolicy Bypass -File "E:\freetoken-rocm\guard-daemon.ps1" -Build "ROCm" || exit /b 1
rem freetoken-desktop-rocm.exe is a patched copy (red tray icon, "FreeToken ROCm" label) made by
rem E:\freetoken-rocm\patch_tray.py. It gets no app updates: re-run the patch after updating FreeToken Desktop.
start "" "C:\Users\CyberODB\AppData\Local\FreeToken Desktop\freetoken-desktop-rocm.exe"
