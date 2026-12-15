@echo off
setlocal
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" setup
set "result=%errorlevel%"
if not "%result%"=="0" echo Setup failed. Read the error above.
if not defined LANGUAGEAGENT_NONINTERACTIVE pause
exit /b %result%
