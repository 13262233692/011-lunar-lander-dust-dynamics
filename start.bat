@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

title 月球探测器着陆与月壤扰动模拟系统 - 启动器

echo.
echo ╔══════════════════════════════════════════════════════════════╗
echo ║     月球探测器自主着陆与月壤扰动模拟系统                       ║
echo ║     Lunar Lander & Dust Dynamics Simulation System            ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

where node >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Node.js，请先安装 Node.js 18+
    echo 下载地址: https://nodejs.org/
    pause
    exit /b 1
)

where python >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.9+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/5] 检测环境通过
echo       Node.js:  $(node --version)
for /f "delims=" %%i in ('node --version') do echo       Node.js:  %%i
for /f "delims=" %%i in ('python --version 2^>^&1') do echo       Python:   %%i
echo.

if not exist "node_modules" (
    echo [2/5] 安装根目录依赖...
    call npm install --no-audit --no-fund
    if errorlevel 1 (
        echo [错误] 根目录依赖安装失败
        pause
        exit /b 1
    )
) else (
    echo [2/5] 根目录依赖已存在，跳过
)

if not exist "backend\node_modules" (
    echo [3/5] 安装中台服务依赖...
    cd backend
    call npm install --no-audit --no-fund
    cd ..
    if errorlevel 1 (
        echo [错误] 中台依赖安装失败
        pause
        exit /b 1
    )
) else (
    echo [3/5] 中台服务依赖已存在，跳过
)

if not exist "frontend\node_modules" (
    echo [4/5] 安装前端可视化依赖...
    cd frontend
    call npm install --no-audit --no-fund
    cd ..
    if errorlevel 1 (
        echo [警告] 前端依赖安装失败，将使用 CDN 模式
    )
) else (
    echo [4/5] 前端依赖已存在，跳过
)

echo [5/5] 检查仿真层 Python 依赖...
python -c "import numpy, scipy, websockets" 2>nul
if errorlevel 1 (
    echo       正在安装 Python 依赖 (numpy, scipy, websockets)...
    cd simulation
    python -m pip install -r requirements.txt -q
    cd ..
) else (
    echo       Python 依赖已安装
)

echo.
echo ════════════════════════════════════════════════════════════════
echo   系统就绪！正在启动三层服务...
echo.
echo   📡 中台服务   : http://localhost:3000
echo   🎨 前端可视化 : http://localhost:5173
echo   🔬 仿真引擎   : ws://localhost:8765
echo ════════════════════════════════════════════════════════════════
echo.
echo   提示: 打开浏览器访问 http://localhost:5173
echo         按 Ctrl+C 停止所有服务
echo.

call npm run dev

pause
