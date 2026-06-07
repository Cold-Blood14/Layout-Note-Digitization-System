@echo off
REM ===========================================================================
REM run_eval.bat  --  clean run over the frozen eval set (T1..T5).
REM
REM Produces, per input image, one self-contained folder:
REM   out_hybrid\<stem>\
REM       <stem>_input.png          original page
REM       <stem>_preprocessed.png   deskewed + ghost-clean (recognizer input)
REM       <stem>_p001_regions.png   region overlay (debugged regions)
REM       <stem>.html  <stem>.json  <stem>.md
REM
REM And the raw whole-page baseline (degenerate-guard bypassed) for FAIR CER:
REM   out_vlm_raw\<stem>.json
REM
REM Run from the project root:  run_eval.bat
REM ===========================================================================
setlocal enabledelayedexpansion

set IMGDIR=data\eval

if not exist "%IMGDIR%" (
  echo [error] %IMGDIR% not found. Run from the project root.
  exit /b 1
)

REM --- Optional: start from clean output dirs (uncomment to wipe prior runs) --
REM if exist out_hybrid  rmdir /s /q out_hybrid
REM if exist out_vlm_raw rmdir /s /q out_vlm_raw

REM --- Hybrid arm: per-image folders WITH the region overlay -----------------
for %%F in (%IMGDIR%\*.png) do (
  echo.
  echo ===== %%~nF : HYBRID =====
  python -m pipeline.run_hybrid "%%F" --hybrid --out-dir out_hybrid
)

REM --- Baseline: raw whole-page VLM, guard bypassed, for fair CER ------------
echo.
echo ===== RAW WHOLE-PAGE BASELINE =====
python -m scripts.vlm_raw_capture %IMGDIR% --out out_vlm_raw

REM --- Optional: guarded --vlm arm, only to DEMONSTRATE the over-rejection ---
REM --- finding (dense pages get zeroed). Not the scored baseline. ------------
REM for %%F in (%IMGDIR%\*.png) do (
REM   python -m pipeline.run_hybrid "%%F" --vlm --out-dir out_vlm
REM )

echo.
echo [done] hybrid folders -> out_hybrid\    baseline -> out_vlm_raw\
echo [next] python -m scripts.evaluate --gt-text data\eval\gt_text --system hybrid=out_hybrid --system vlm=out_vlm_raw --out outputs\eval
endlocal
