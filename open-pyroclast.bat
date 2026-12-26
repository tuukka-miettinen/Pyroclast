@echo off
rem Double-click: opens Pyroclast's page in the browser, http://127.0.0.1:8090. Closing this window also stops the model that was started there.
title Pyroclast
set "EXE=%~dp0pyroclast.exe"
if not exist "%EXE%" set "EXE=%~dp0target\release\pyroclast.exe"
if exist "%EXE%" goto run
echo pyroclast.exe was not found beside this file or in target\release. Build it first: cargo build --release
pause
exit /b 1
:run
"%EXE%" ui %*
if errorlevel 1 pause
