@echo off
:: FLUXNATION Low-VRAM Profile
:: For GPUs with 8-12GB VRAM (RTX 3060, 3070, etc.)
:: Aggressive spike + step caching to minimize attention memory
:: Quality trade-off is real but generation is POSSIBLE where it wasn't before

set CUDA_LAUNCH_BLOCKING=0
set TORCH_CUDNN_V8_API_ENABLED=1
set FLUX_SPIKE=1
set FLUX_SPIKE_SWITCH=0.15
set FLUX_SPIKE_CAP=0.20
set FLUX_SPIKE_TAU=0.03
set FLUX_SPIKE_CACHE=1
py -3.10 -s ComfyUI\main.py --windows-standalone-build --fast --dont-upcast-attention --disable-cuda-malloc --lowvram
pause
