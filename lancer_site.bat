@echo off
rem Lance la page web locale (http://127.0.0.1:8050). Au premier lancement, installe ce qu il faut dans .venv-site.
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist ".venv-site\installe.txt" (
  echo Premiere installation, quelques minutes...
  py -3.12 -m venv .venv-site || goto erreur
  ".venv-site\Scripts\python.exe" -m pip install -r requirements-cpu.txt || goto erreur
  echo ok> ".venv-site\installe.txt"
)
".venv-site\Scripts\python.exe" serveur.py %*
if errorlevel 1 goto erreur
exit /b
:erreur
echo.
echo Le lancement a echoue. Le message ci-dessus dit pourquoi.
pause
