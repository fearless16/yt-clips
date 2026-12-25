@echo off
setlocal
chcp 65001 >nul
title YT CLIPS
cd /d "%~dp0"
rem ESC starts a terminal colour. G gold, B blue, D grey, R red, N normal.
for /f %%a in ('echo prompt $E ^| cmd') do set "ESC=%%a"
set "G=%ESC%[1;93m"
set "B=%ESC%[1;94m"
set "D=%ESC%[90m"
set "R=%ESC%[1;91m"
set "N=%ESC%[0m"
if defined NO_COLOR for %%c in (G B D R N) do set "%%c="

echo.
echo   %G%YT CLIPS%N%  %D%cricket stream se Shorts%N%
echo   %D%----------------------------------------------------------%N%
echo.

set "PY=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
rem Stream used when QUICK gets no URL; its video is already in input\video id\
set "LAST_URL=https://www.youtube.com/watch?v=9WE0lFgxwB4"
if not exist "%PY%" (
    echo   %R%ERROR%N%  Python nahi mila: %PY%
    pause
    exit /b 1
)

rem ---- Collect all answers before starting work ----
echo   %B%1%N%  Naya stream      %D%URL do: download se lekar Shorts tak sab kuch%N%
echo   %B%2%N%  Purana stream    %D%pehle se download he, sirf Shorts banao  (Enter)%N%
echo   %B%3%N%  Test run         %D%kuch asli nahi hota, sirf check%N%
echo.
set "MODE="
set /p "MODE=%G%  Kya karna he? [1/2/3]%N% "

if "%MODE%"=="" goto askquick
if "%MODE%"=="2" goto askquick
if "%MODE%"=="3" goto dry

set "URL="
set /p "URL=%G%  YouTube URL:%N% "
if "%URL%"=="" (
    echo   %D%URL nahi diya, isliye purana stream chalega.%N%
    goto askquick
)

rem Publishing is OPT-IN: no YouTube or Instagram upload without explicit y.
set "UPLOAD="
set /p "UPLOAD=%G%  YouTube par upload bhi karna he? [y/N]%N% "
if /i "%UPLOAD%"=="y" goto upload
goto full

:askquick
set "URL=%LAST_URL%"
echo   %D%Enter = %LAST_URL%%N%
set /p "URL=%G%  Stream URL:%N% "
goto quick

:full
echo.
echo   %D%Shorts ban rahe hain. Kuch upload nahi hoga.%N%
"%PY%" -m automation.cli "%URL%" --source-scoped --skip-instagram
if errorlevel 1 goto failed
goto done

:upload
echo.
echo   %D%YouTube login check ho raha he...%N%
"%PY%" -c "import sys, utils.token_refresh as t; sys.exit(0 if t.ensure_fresh_tokens(True) else 1)"
if errorlevel 1 (
    echo   %R%ERROR%N%  YouTube login nahi hua, isliye kuch shuru nahi kiya.
    goto failed
)
echo.
echo   %D%Shorts banenge, phir YouTube par schedule honge.%N%
"%PY%" -m automation.cli "%URL%" --source-scoped --upload --schedule --skip-instagram
if errorlevel 1 goto failed
goto done

:quick
echo.
echo   %D%Shorts ban rahe hain. Kuch upload nahi hoga.%N%
"%PY%" -X utf8 -m automation.cli "%URL%" --skip-download --source-scoped --skip-instagram
if errorlevel 1 goto failed
goto done

:dry
echo.
echo   %D%Test run...%N%
"%PY%" dry_run.py "https://youtu.be/test" --skip-download --skip-transcribe
if errorlevel 1 goto failed
goto done

:done
echo.
echo   %D%Khatam. Upar likha he ki kya bana. Koi bhi key dabao.%N%
pause >nul
exit /b 0

:failed
echo.
echo   %R%Poora nahi hua.%N%  Upar laal lines aur PROBLEMS dekho. Poora log: logs\pipeline.log
echo   %D%Koi bhi key dabao.%N%
pause >nul
exit /b 1
