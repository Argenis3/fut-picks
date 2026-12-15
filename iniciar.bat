@echo off
REM Doble clic para arrancar la app en Windows.
cd /d "%~dp0"
if not exist .venv (
  echo Creando entorno virtual...
  python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
) else (
  call .venv\Scripts\activate.bat
)
REM Instala lo que falte (si no hay nada nuevo, tarda un par de segundos)
pip install -q -r requirements.txt
streamlit run app.py
