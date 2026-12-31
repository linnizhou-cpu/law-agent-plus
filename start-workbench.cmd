@echo off
cd /d "%~dp0"
where uv >nul 2>&1
if errorlevel 1 (
  python -m pip install -r requirements-demo.txt && python run_workbench.py
) else (
  uv run --python 3.12 --with-requirements requirements-demo.txt python run_workbench.py
)
if errorlevel 1 pause