@echo off
setlocal

for /L %%i in (1,1,15) do (
    echo Processing t%%i.png ...
    python -m pipeline.run_hybrid "data/raw/t%%i.png" --hybrid --debug --out-dir "output_final/t%%i"
)

echo.
echo All files processed.
pause