@echo off
setlocal
set "ROOT=%~dp0..\.."
set "BUNDLE=%ROOT%\ffecs_grouping_explorer_20261201"

if not exist "%BUNDLE%\data\bundle.json" (
  echo Saved explorer data not found: "%BUNDLE%\data"
  exit /b 1
)
if not exist "%BUNDLE%\pixi.toml" (
  echo Explorer Pixi environment not found: "%BUNDLE%\pixi.toml"
  exit /b 1
)
where pixi >nul 2>nul
if errorlevel 1 (
  echo pixi is not installed. Install it once, then start this file again.
  exit /b 1
)

set "FFECS_EXPLORER_DATA=%BUNDLE%\data"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8051"

pushd "%BUNDLE%"
if errorlevel 1 exit /b 1
pixi run python "%ROOT%\src\grouping_explorer\server.py" --port %PORT% --no-browser
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
