@echo off
rem ROCm shim for FreeToken Desktop: sets MSVC + ROCm env, then runs the ROCm-fork ft.
rem For "serve" it adds --cuda-graph-max-bs %FT_GRAPH_MAX_BS% before the caller's args (default auto = no flag).
setlocal
set "REPO=E:\freetoken-rocm"
rem 2026-12-05: SRC = the tree this script sits in (was hardcoded E:\freetoken-024), so a worktree runs its own code.
for %%I in ("%~dp0..") do set "SRC=%%~fI"
set "PYTHONPATH=%SRC%\python"
rem FT_EXTRA_PYTHONPATH (2026-12-05): side-installed libraries tried ahead of the venv, e.g. a newer triton-windows.
if defined FT_EXTRA_PYTHONPATH set "PYTHONPATH=%FT_EXTRA_PYTHONPATH%;%SRC%\python"
set "FREETOKEN_ROCM_ARCH=gfx1201"
set "CPATH=%REPO%\.venv\Lib\site-packages\_rocm_sdk_devel\include"
set "ROCM=%REPO%\.venv\Lib\site-packages\_rocm_sdk_core"
rem 2026-12-11: vcvarsall costs ~5 s a start (measured), so its variables are cached in .vcvars-x64.cmd (scripts\vcvars-cache.py).
rem The cache is rebuilt when missing or when the cl.exe it names is gone; vcvarsall itself runs only if that fails. Undo: git checkout bin/ft.cmd.
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
set "VCCACHE=%SRC%\.vcvars-x64.cmd"
if not exist "%VCCACHE%" "%REPO%\.venv\Scripts\python.exe" "%SRC%\scripts\vcvars-cache.py" "%VCCACHE%" "%VCVARS%" >nul 2>&1
if exist "%VCCACHE%" call "%VCCACHE%"
if defined VCToolsInstallDir if exist "%VCToolsInstallDir%bin\Hostx64\x64\cl.exe" goto :vcdone
if exist "%VCCACHE%" del "%VCCACHE%"
call "%VCVARS%" x64 >nul 2>&1
:vcdone
set "HIP_PATH=%ROCM%"
set "ROCM_HOME=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "TVM_FFI_ROCM_ARCH_LIST=gfx1201"
set "PYTORCH_ROCM_ARCH=gfx1201"
set "TRITON_OVERRIDE_ARCH=gfx1201"
set "ROCM_SDK_TARGET_FAMILY=gfx1201"
set "HIP_DEVICE_LIB_PATH=%ROCM%\lib\llvm\amdgcn\bitcode"
set "TVM_FFI_CACHE_DIR=%SRC%\.tvm-ffi-cache"
set "PATH=%ROCM%\bin;%REPO%\.venv\Lib\site-packages\_rocm_sdk_libraries\bin;%REPO%\.venv\Scripts;%PATH%"
set "CC=%ROCM%\lib\llvm\bin\clang-cl.exe"
set "ARGS=%*"
rem %ARGS% inside a ( ) block expands before the block runs, so strip "serve" here, outside it (fixed 2026-11-05).
if /i "%~1"=="serve" goto :serve
"%REPO%\.venv\Scripts\ft.exe" %ARGS%
exit /b %ERRORLEVEL%
:serve
set "ARGS=%ARGS:~5%"
rem 2026-11-14: default auto = no flag, the engine sets graph bs = --max-running-requests (upstream). Undo: default back to 1.
if not defined FT_GRAPH_MAX_BS set "FT_GRAPH_MAX_BS=auto"
set "GRAPH_ARG=--cuda-graph-max-bs %FT_GRAPH_MAX_BS%"
if /i "%FT_GRAPH_MAX_BS%"=="auto" set "GRAPH_ARG="
"%REPO%\.venv\Scripts\ft.exe" serve %GRAPH_ARG% %ARGS%
exit /b %ERRORLEVEL%
