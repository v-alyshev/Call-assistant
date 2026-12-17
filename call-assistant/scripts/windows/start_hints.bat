@echo off
rem Двойной щелчок запускает start_hints.ps1 (обходит запрет запуска скриптов PowerShell)
powershell -NoExit -ExecutionPolicy Bypass -File "%~dp0start_hints.ps1"
