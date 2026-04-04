@echo off
setlocal

REM FLUXNATION FP16 Build — 30-series (SM 86, Ampere)
REM Compatible with RTX 3060/3070/3080/3090

set "VSVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VSVARS%" (
  echo [flux_ext] ERROR: VS 2022 vcvars64.bat not found
  exit /b 1
)

call "%VSVARS%" || exit /b 1

set DISTUTILS_USE_SDK=1

echo [flux_ext] Building FLUXNATION FP16 for 30-series (SM 86)...
py -3.10 setup_ext.py install
if errorlevel 1 (
  echo [flux_ext] Build FAILED
  exit /b 1
)

echo [flux_ext] Build succeeded! flux_ext (FP16, SM 86) is now installed.
echo [flux_ext] Restart ComfyUI to use the new kernel.
