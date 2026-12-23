@echo off
rem Runs pytest in the ROCm fork env (same setup as ft.cmd), on the tree this script sits in. Usage: ft-pytest.cmd <pytest args>
rem The GPU is hidden, so GPU tests skip themselves: on 2026-12-23 the PC blue-screened during a GPU test run.
rem FT_TEST_GPU=1 lets the tests use the GPU; first stop anything else that uses it.
setlocal
set "REPO=E:\freetoken-rocm"
for %%I in ("%~dp0..") do set "SRC=%%~fI"
if not "%FT_TEST_GPU%"=="1" (set "HIP_VISIBLE_DEVICES=-1" & set "CUDA_VISIBLE_DEVICES=-1")
set "PYTHONPATH=%SRC%\python"
set "FREETOKEN_ROCM_ARCH=gfx1201"
set "CPATH=%REPO%\.venv\Lib\site-packages\_rocm_sdk_devel\include"
set "ROCM=%REPO%\.venv\Lib\site-packages\_rocm_sdk_core"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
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
cd /d "%SRC%"
rem Temp files go to T:, and only failed tests keep theirs: one test writes a 9 GB checkpoint per variant, more than C: can hold.
if not defined PYTEST_DEBUG_TEMPROOT set "PYTEST_DEBUG_TEMPROOT=T:\pytest-tmp"
if not exist "%PYTEST_DEBUG_TEMPROOT%" mkdir "%PYTEST_DEBUG_TEMPROOT%"
if "%FT_TEST_GPU%"=="1" (echo [ft-pytest] %SRC%, GPU ON) else (echo [ft-pytest] %SRC%, GPU hidden)
"%REPO%\.venv\Scripts\python.exe" -m pytest -o tmp_path_retention_policy=failed %*
exit /b %ERRORLEVEL%
