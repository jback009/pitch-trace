@echo off
rem One-time setup for "Lead only": a second private Python environment (.venv-lead) with the karaoke model's tools.
cd /d "%~dp0"
if not exist .venv-lead (
    echo Creating the lead-split environment...
    py -3.14 -m venv .venv-lead || py -3 -m venv .venv-lead
)
echo Installing packages (about 1 GB download, can take several minutes)...
.venv-lead\Scripts\python.exe -m pip install --upgrade pip
.venv-lead\Scripts\python.exe -m pip install -r requirements-lead.txt || goto failed
.venv-lead\Scripts\python.exe -m pip install --no-deps audio-separator==0.49.1 || goto failed
.venv-lead\Scripts\python.exe -c "import shutil, imageio_ffmpeg; shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), r'.venv-lead\Scripts\ffmpeg.exe')" || goto failed
echo.
echo Done. In Pitch Trace, tick "Lead only" on a song with heavy backing vocals.
pause
exit /b 0
:failed
echo.
echo Install failed. Scroll up for the error.
pause
exit /b 1
