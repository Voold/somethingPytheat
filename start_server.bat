@echo off
setlocal
cd /d "%~dp0"

rem Default host/port
set HOST=127.0.0.1
set PORT=8005

rem If first arg is 'local', run uvicorn locally. Otherwise try Docker Compose.
if /I "%~1"=="local" (
    shift
    if not "%~1"=="" set PORT=%~1

    set PYTHON_EXE=
    if exist "%~dp0.venv\Scripts\python.exe" (
        set PYTHON_EXE=%~dp0.venv\Scripts\python.exe
    ) else (
        for /f "delims=" %%I in ('where python.exe 2^>nul') do (
            set PYTHON_EXE=%%I
            goto :py_found
        )
        for /f "delims=" %%I in ('where py.exe 2^>nul') do (
            set PYTHON_EXE=%%I
            goto :py_found
        )
    )
    :py_found
    if "%PYTHON_EXE%"=="" (
        echo Python not found. Install or activate venv and retry.
        pause
        exit /b 1
    )
    echo Starting local UVicorn on %HOST%:%PORT% using %PYTHON_EXE%
    "%PYTHON_EXE%" -m uvicorn main:app --host %HOST% --port %PORT%
    pause
    exit /b 0
)

rem Default: run with Docker Compose
echo Starting service with Docker Compose...
where docker >nul 2>nul
if errorlevel 1 (
    echo Docker not found in PATH. To run locally use: start_server.bat local [port]
    pause
    exit /b 1
)

echo Checking Docker engine...
docker info >nul 2>nul
if errorlevel 1 (
    echo Docker engine is not ready. Start Docker Desktop and try again.
    pause
    exit /b 1
)

echo Building image...
docker compose build
if errorlevel 1 (
    echo Failed to build Docker image. Check the build output above.
    pause
    exit /b 1
)

echo Starting container...
docker compose up -d
if errorlevel 1 (
    echo Failed to start Docker Compose. Check Docker Desktop and compose file.
    pause
    exit /b 1
)

echo Service started. Recent container logs:
docker compose logs --tail 20 app
echo To run locally instead: start_server.bat local [port]
echo Press any key to close this window...
pause >nul
exit /b 0
