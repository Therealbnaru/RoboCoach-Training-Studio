@echo off
if exist "%~dp0.venv\Scripts\pythonw.exe" (
  "%~dp0.venv\Scripts\pythonw.exe" "%~dp0studio.py"
  exit /b
)
"%USERPROFILE%\Documents\Codex\2026-11-15\alr\work\labeling-studio-env\Scripts\pythonw.exe" "%~dp0studio.py"
