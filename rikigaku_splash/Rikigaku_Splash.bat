@echo off
cd /d "%~dp0"
title Rikigaku Splash - 力学水撃場

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [Error] Python が見つかりません。Python 3.10 以上をインストールしてください。
    pause > nul
    exit /b 1
)

python -c "import numpy, scipy, PIL, cv2" >nul 2>&1
if %errorlevel% neq 0 (
    echo [Rikigaku Splash] 初回セットアップ: 必要ライブラリをインストールしています...
    python -m pip install -r requirements.txt --quiet
)

echo [Rikigaku Splash] Starting...
python -m splash.bridge_server
echo.
echo [End / Error] Press any key to close...
pause > nul
