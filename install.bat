@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title 旧录像清晰化修复工具 - 环境安装

rem 用法：install.bat [/auto] [/mirror | /official]
rem   /auto      安装结束后不暂停（由 start_server.bat 自动调用时使用）
rem   /mirror    直接使用国内镜像，不再询问
rem   /official  直接使用官方源，不再询问
set "AUTO="
set "MIRROR="
for %%A in (%*) do (
    if /i "%%A"=="/auto" set "AUTO=1"
    if /i "%%A"=="/mirror" set "MIRROR=Y"
    if /i "%%A"=="/official" set "MIRROR=N"
)

echo ==============================================================
echo   旧录像清晰化修复工具 - 一键安装
echo   将创建 .venv 虚拟环境、安装依赖，并下载 FFmpeg 与模型权重（约 1GB）
echo   所有文件都保存在本项目目录内，不会占用其他位置的大量空间。
echo ==============================================================
echo.

rem ---------- 1. 查找 Python 3.10 ~ 3.13（64 位） ----------
set "PY="
for %%C in ("py -3.13" "py -3.12" "py -3.11" "py -3.10" "python") do (
    if not defined PY (
        %%~C -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32 else 1)" >nul 2>nul && set "PY=%%~C"
    )
)
if not defined PY (
    echo [错误] 未找到可用的 Python。需要 64 位 Python 3.10 ~ 3.13。
    echo        请先安装：https://www.python.org/downloads/windows/
    echo        安装时务必勾选 "Add python.exe to PATH"，装好后重新运行本脚本。
    if not defined AUTO pause
    exit /b 1
)
echo [信息] 使用 Python：%PY%

rem ---------- 2. 创建虚拟环境 ----------
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 创建虚拟环境 .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败。
        if not defined AUTO pause
        exit /b 1
    )
) else (
    echo [1/4] 已存在虚拟环境 .venv，跳过创建。
)
set "VPY=%~dp0.venv\Scripts\python.exe"
set "PIP_CACHE_DIR=%~dp0.cache\pip"

rem ---------- 3. 选择下载源 ----------
if not defined MIRROR (
    echo.
    echo 是否使用国内镜像加速下载？阿里云镜像，国内网络推荐。
    choice /C YN /N /M "使用国内镜像请按 Y，使用官方源请按 N："
    if errorlevel 2 (set "MIRROR=N") else (set "MIRROR=Y")
)
if /i "%MIRROR%"=="Y" (
    set "PIP_ARGS=-i https://mirrors.aliyun.com/pypi/simple/"
    set "TORCH_ARGS=-f https://mirrors.aliyun.com/pytorch-wheels/cu126/ -i https://mirrors.aliyun.com/pypi/simple/"
    set "TORCH_CPU_ARGS=-i https://mirrors.aliyun.com/pypi/simple/"
    set "GITHUB_PROXY=https://ghfast.top/,https://gh-proxy.com/"
) else (
    set "PIP_ARGS="
    set "TORCH_ARGS=--index-url https://download.pytorch.org/whl/cu126"
    set "TORCH_CPU_ARGS=--index-url https://download.pytorch.org/whl/cpu"
)

rem ---------- 4. 安装 PyTorch ----------
set "HAS_NV="
where nvidia-smi >nul 2>nul && set "HAS_NV=1"

echo.
"%VPY%" -c "import torch" >nul 2>nul
if not errorlevel 1 (
    echo [2/4] PyTorch 已经装好，跳过约 2.5GB 的下载。
    goto deps
)
"%VPY%" -m pip install --upgrade pip %PIP_ARGS%
if defined HAS_NV (
    echo [2/4] 检测到 NVIDIA 显卡，安装 PyTorch CUDA 版，约 2.5GB。这一步只在第一次需要。
    "%VPY%" -m pip install "torch==2.9.1+cu126" "torchvision==0.24.1+cu126" %TORCH_ARGS%
) else (
    echo [2/4] 未检测到 NVIDIA 显卡，安装 PyTorch CPU 版。
    echo        CPU 模式可以运行，但速度非常慢，仅建议处理很短的片段。
    "%VPY%" -m pip install torch torchvision %TORCH_CPU_ARGS%
)
if errorlevel 1 (
    echo [错误] PyTorch 安装失败，请检查网络后重新运行本脚本，已下载的部分会被复用。
    if not defined AUTO pause
    exit /b 1
)

:deps
rem ---------- 5. 安装其余依赖 ----------
echo.
echo [3/4] 检查其余依赖，已经装好的会直接跳过 ...
"%VPY%" -m pip install -r backend\requirements.txt %PIP_ARGS%
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络后重新运行本脚本。
    if not defined AUTO pause
    exit /b 1
)

rem ---------- 6. 下载 FFmpeg 与模型权重 ----------
echo.
echo [4/4] 下载 FFmpeg 与模型权重，已存在的文件会自动跳过 ...
"%VPY%" -m backend.setup_assets
if errorlevel 1 (
    echo [警告] 部分文件下载失败。可以稍后启动程序，在页面里点击「一键自动检测并补全组件」重试。
)

echo.
"%VPY%" -c "import torch; print('PyTorch', torch.__version__, '| CUDA 可用:', torch.cuda.is_available())"
echo.
echo ==============================================================
echo   安装完成。双击 start_server.bat 启动程序。
echo ==============================================================
if not defined AUTO pause
exit /b 0
