@echo off
rem ===========================================================================
rem  BELLWETHER launcher
rem
rem  There is no GUI yet -- the viewer is phase 7.  This is the entry point to
rem  the toolchain: it bootstraps the virtual environment on first run, then
rem  runs the tests, the demo, or the plot scripts.
rem
rem  Double-click for a menu, or pass a command:
rem      bellwether            menu
rem      bellwether gui        open the design viewer
rem      bellwether setup      create .venv and install dependencies
rem      bellwether demo       build one nozzle of each family, write exports
rem      bellwether test       run the test suite
rem      bellwether plots      regenerate the dev_plots figures
rem      bellwether validate   run the validation suite
rem      bellwether shell      python REPL with the package importable
rem      bellwether clean      remove caches and generated figures
rem ===========================================================================

setlocal EnableExtensions
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"
set "INTERACTIVE="

if "%~1"=="" set "INTERACTIVE=1"

if /i "%~1"=="setup"  goto cmd_setup
if /i "%~1"=="demo"   goto need_venv
if /i "%~1"=="test"   goto need_venv
if /i "%~1"=="plots"  goto need_venv
if /i "%~1"=="validate" goto need_venv
if /i "%~1"=="gui"   goto need_venv
if /i "%~1"=="shell"  goto need_venv
if /i "%~1"=="clean"  goto cmd_clean
if /i "%~1"=="help"   goto cmd_help
if /i "%~1"=="-h"     goto cmd_help
if /i "%~1"=="--help" goto cmd_help
if "%~1"==""          goto menu

echo.
echo   Unknown command: %~1
set "BADARG=1"
goto cmd_help


rem ---------------------------------------------------------------------------
:menu
echo.
echo   BELLWETHER -- nozzle design workbench
echo   ------------------------------------
echo.
echo     1.  GUI       open the design viewer
echo     2.  Demo      build one nozzle of each family, write CFD exports
echo     3.  Test      run the test suite
echo     3.  Plots     regenerate the figures in dev_plots\
echo     5.  Shell     python prompt with the package importable
echo     7.  Validate  run the validation suite
echo     6.  Setup     create or repair the virtual environment
echo     8.  Quit
echo.
set "CHOICE="
set /p "CHOICE=  Choose [1-8]: "
echo.
if "%CHOICE%"=="1" set "ACTION=gui"   & goto need_venv
if "%CHOICE%"=="2" set "ACTION=demo"  & goto need_venv
if "%CHOICE%"=="3" set "ACTION=test"  & goto need_venv
if "%CHOICE%"=="4" set "ACTION=plots" & goto need_venv
if "%CHOICE%"=="7" set "ACTION=validate" & goto need_venv
if "%CHOICE%"=="5" set "ACTION=shell" & goto need_venv
if "%CHOICE%"=="6" goto cmd_setup
if "%CHOICE%"=="8" goto done
echo   Not one of the options.
goto menu


rem ---------------------------------------------------------------------------
:need_venv
if not exist "%PY%" (
    echo   No virtual environment found -- setting one up first.
    echo.
    call :setup_venv
    if errorlevel 1 goto fail
)
if not defined ACTION set "ACTION=%~1"
if /i "%ACTION%"=="demo"  goto run_demo
if /i "%ACTION%"=="test"  goto run_test
if /i "%ACTION%"=="plots" goto run_plots
if /i "%ACTION%"=="validate" goto run_validate
if /i "%ACTION%"=="gui" goto run_gui
if /i "%ACTION%"=="shell" goto run_shell
goto cmd_help


rem ---------------------------------------------------------------------------
:run_demo
echo   Building contours and writing exports...
"%PY%" examples\demo.py
if errorlevel 1 goto fail
goto done

:run_test
echo   Running the test suite (about 90 seconds)...
echo.
"%PY%" -m pytest -q
if errorlevel 1 goto fail
goto done

:run_plots
echo   Regenerating figures in dev_plots\ ...
echo.
"%PY%" dev_plots\plot_gasdynamics.py
if errorlevel 1 goto fail
"%PY%" dev_plots\plot_moc.py
if errorlevel 1 goto fail
"%PY%" dev_plots\plot_contours.py
if errorlevel 1 goto fail
"%PY%" dev_plots\plot_dualbell.py
if errorlevel 1 goto fail
"%PY%" dev_plots\plot_performance.py
if errorlevel 1 goto fail
echo.
echo   Figures written to dev_plots\
goto done

:run_gui
echo   Opening the viewer...
"%PY%" ui\app.py
if errorlevel 1 goto fail
goto done

:run_validate
echo   Running the validation suite...
"%PY%" validation\run_validation.py
if errorlevel 1 goto fail
goto done

:run_shell
echo   Python prompt.  Try:
echo.
echo       from core.contours.rao import rao_contour
echo       from math import radians
echo       c = rao_contour(throat_radius=0.05, area_ratio=25.0, gamma=1.2,
echo                       theta_n=radians(30), theta_e=radians(9))
echo       c.summary()
echo.
"%PY%" -i -c "import sys; sys.path.insert(0, '.')"
goto done


rem ---------------------------------------------------------------------------
:cmd_setup
call :setup_venv
if errorlevel 1 goto fail
goto done

:setup_venv
rem Find an interpreter to build the venv with.  3.12 is what this project was
rem developed against; 3.11 is the documented minimum.
set "BOOTSTRAP="
py -3.12 --version >nul 2>&1 && set "BOOTSTRAP=py -3.12"
if not defined BOOTSTRAP py -3.11 --version >nul 2>&1 && set "BOOTSTRAP=py -3.11"
if not defined BOOTSTRAP py -3 --version >nul 2>&1 && set "BOOTSTRAP=py -3"
if not defined BOOTSTRAP python --version >nul 2>&1 && set "BOOTSTRAP=python"
if not defined BOOTSTRAP (
    echo.
    echo   No Python interpreter found on PATH.
    echo   Install Python 3.11 or newer from https://www.python.org/downloads/
    echo   and make sure the "py" launcher is included, then run this again.
    exit /b 1
)

echo   Using %BOOTSTRAP% to create %VENV% ...
if not exist "%PY%" %BOOTSTRAP% -m venv "%VENV%"
if not exist "%PY%" (
    echo   Failed to create the virtual environment.
    exit /b 1
)

echo   Installing dependencies ^(numpy, scipy, matplotlib, pytest^)...
"%PY%" -m pip install --upgrade --quiet pip
"%PY%" -m pip install --quiet -e ".[dev]"
if errorlevel 1 (
    echo.
    echo   Dependency installation failed.  If you are offline, the packages
    echo   cannot be fetched; otherwise the pip output above says why.
    exit /b 1
)
echo   Environment ready.
echo.
exit /b 0


rem ---------------------------------------------------------------------------
:cmd_clean
echo   Removing caches and generated figures...
if exist ".pytest_cache" rmdir /s /q ".pytest_cache"
for /d /r %%d in (__pycache__) do @if exist "%%d" rmdir /s /q "%%d"
if exist "dev_plots\*.png" del /q "dev_plots\*.png"
echo   Done.  The virtual environment and runs\ were left alone.
goto done


rem ---------------------------------------------------------------------------
:cmd_help
echo.
echo   BELLWETHER -- nozzle design workbench
echo.
echo   Usage:  bellwether [command]
echo.
echo     gui      open the design viewer
echo     setup    create .venv and install dependencies
echo     demo     build one nozzle of each family, write exports to runs\
echo     test     run the test suite
echo     plots    regenerate the figures in dev_plots\
echo     shell    python prompt with the package importable
echo     validate run the validation suite
echo     clean    remove caches and generated figures
echo     help     this message
echo.
echo   With no command it shows a menu.  There is no GUI yet -- the viewer is
echo   phase 7; see README.md for what each phase covers.
echo.
goto done


rem ---------------------------------------------------------------------------
:fail
echo.
echo   Command failed -- see the output above.
if defined INTERACTIVE pause
endlocal
exit /b 1

:done
if defined INTERACTIVE pause
if defined BADARG endlocal & exit /b 1
endlocal
exit /b 0
