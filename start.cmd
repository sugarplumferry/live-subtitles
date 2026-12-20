@echo off
setlocal
cd /d "%~dp0"
set LLAMA=https://github.com/ggml-org/llama.cpp/releases/download/b13524
set MODEL=Hy-MT3-1.8B-Q8_0.gguf

if not exist .venv\Scripts\python.exe (
  echo [1/3] Installing Python packages, about 2 GB...
  py -3.11 -m venv .venv || goto :fail
  .venv\Scripts\python -m pip install -r requirements.txt || goto :fail
)
if not exist bin\llama\llama-server.exe (
  echo [2/3] Downloading llama.cpp, about 670 MB...
  if not exist bin\llama mkdir bin\llama
  curl -fL -o bin\cudart.zip %LLAMA%/cudart-llama-bin-win-cuda-13.5-x64.zip || goto :fail
  curl -fL -o bin\llama.zip %LLAMA%/llama-b13524-bin-win-cuda-13.5-x64.zip || goto :fail
  "%SystemRoot%\System32\tar.exe" -xf bin\cudart.zip -C bin\llama || goto :fail
  "%SystemRoot%\System32\tar.exe" -xf bin\llama.zip -C bin\llama || goto :fail
  del bin\cudart.zip bin\llama.zip
)
if not exist models\*.gguf (
  echo [3/3] Downloading the translation model, about 1.9 GB...
  if not exist models mkdir models
  curl -fL -o models\%MODEL%.part https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/%MODEL% || goto :fail
  ren models\%MODEL%.part %MODEL%
)
start "" .venv\Scripts\pythonw.exe app.py
exit /b
:fail
echo Install failed. Run start.cmd again to retry.
pause
