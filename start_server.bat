@echo off
chcp 65001 >nul
title 旧录像清晰化修复工具 (127.0.0.1:8765)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo 首次运行，先自动安装运行环境。装好以后再打开，不会重新下载。
    call install.bat /auto
) else (
    ".venv\Scripts\python.exe" -c "import torch" >nul 2>nul
    if errorlevel 1 (
        echo 运行环境不完整，开始补装。已经下载过的文件会跳过。
        call install.bat /auto
    ) else (
        echo 运行环境已就绪，直接启动，不再下载 PyTorch。
    )
)
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 运行环境未安装完成，无法启动。请查看上方提示后重新运行。
    pause
    exit /b 1
)

echo ==============================================================
echo   旧录像清晰化修复工具 - 服务启动中 ...
echo   服务地址：http://127.0.0.1:8765
echo   提示：请保持此窗口开启，几秒后浏览器会自动打开工作台界面
echo ==============================================================

start "" cmd /c "timeout /t 8 /nobreak >nul & start http://127.0.0.1:8765"
".venv\Scripts\python.exe" -m backend.main
pause
