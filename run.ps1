# Start the Fourier epicycle drawing app at http://localhost:8510
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
if (-not (Test-Path ".venv\Scripts\streamlit.exe")) {
    uv venv --python 3.12 .venv
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
}
Start-Process "http://localhost:8510"
& .venv\Scripts\streamlit.exe run app.py --server.port 8510 --server.headless true
