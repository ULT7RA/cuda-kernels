@echo off
setlocal

REM FLUXNATION FP16 Build — 10-series (SM 61, Pascal)
REM Compatible with GTX 1060/1070/1080/1080 Ti

set "VSVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VSVARS%" (
  echo [flux_ext] ERROR: VS 2022 vcvars64.bat not found
  exit /b 1
)

call "%VSVARS%" || exit /b 1

set DISTUTILS_USE_SDK=1

echo [flux_ext] Building FLUXNATION FP16 for 10-series (SM 61)...
py -3.10 setup_ext.py install
if errorlevel 1 (
  echo [flux_ext] Build FAILED
  exit /b 1
)

echo [flux_ext] Build succeeded! flux_ext (FP16, SM 61) is now installed.
echo [flux_ext] Restart ComfyUI to use the new kernel.
