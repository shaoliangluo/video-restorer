@echo off
chcp 65001 >nul
title 本地 AI 老视频清晰化修复工具 (127.0.0.1:8765)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\python.exe
    pause
    exit /b 1
)

echo ==============================================================
echo   本地 AI 老视频清晰化修复工具 - 后端调度与推理服务启动中...
echo   服务地址: http://127.0.0.1:8765
echo   提示: 请保持此窗口开启，浏览器将自动打开工作台界面
echo ==============================================================

start "" "http://127.0.0.1:8765"
".venv\Scripts\python.exe" -m backend.main
pause
