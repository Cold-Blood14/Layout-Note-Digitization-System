# Layout-Aware Multilingual Academic Note Digitization System

End-to-end pipeline that takes a photo or PDF of handwritten academic notes
and emits an editable HTML document plus a hierarchical JSON. Text regions
are OCR-recognized; tables and figures are preserved as inline images;
mathematical formulas are converted to LaTeX where possible.

## Architecture

```
Input (image | PDF)
        │
        ▼
Page rendering ──► Optional preprocess (deskew, CLAHE)
        │
        ▼
Layout detection (LayoutParser EfficientDet PubLayNet)
        │
        ▼
Region routing
   ├─ Text/Title/List ──► Line segmentation ──► Script detect ──► TrOCR (en) or Tesseract (bn)
   ├─ Table           ──► Embedded image
   ├─ Figure          ──► Try Pix2Tex (formula); fall back to image
   └─ Unclassified    ──► Try Pix2Tex; fall back to image
        │
        ▼
Outputs:
   - <name>.html  (self-contained, MathJax-rendered, editable)
   - <name>.json  (hierarchical, machine-readable, per proposal Objective 4)
```

## Installation

### 1. Python environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
```

### 2. PyTorch (install first, separately)

For RTX 50-series GPUs (Blackwell architecture) you MUST use PyTorch 2.6+
with CUDA 12.8 wheels. The default `pip install torch` ships a CPU-only build.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Verify:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Should print `True RTX 5070` (or your GPU).

### 3. Project dependencies

```bash
pip install -r requirements.txt
```

### 4. Tesseract system binary (for Bangla OCR)

- Windows: install from https://github.com/UB-Mannheim/tesseract/wiki .
  Check the **Bengali** language pack during setup. If `tesseract.exe`
  is not on PATH, add this near the top of your run script:
  ```python
  import pytesseract
  pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
  ```
- Ubuntu:
  ```bash
  sudo apt install tesseract-ocr tesseract-ocr-ben
  ```

Verify:
```bash
python -c "import pytesseract; print(pytesseract.get_languages())"
```
Should include `'ben'` and `'eng'`.

## Usage

### Single image
```bash
python -m pipeline.run test_data/t1.jpg
```

### PDF
```bash
python -m pipeline.run notes.pdf
```

### Flags
```
--out-dir DIR        directory for outputs (default: outputs)
--no-cuda            force CPU
--no-bangla          skip Bangla routing (TrOCR only)
--no-pix2tex         skip math formula recognition
--preprocess         enable deskew + contrast normalization
--debug              verbose per-region logging
```

### Example with all flags
```bash
python -m pipeline.run my_notes.pdf --out-dir outputs --debug --preprocess
```

## Outputs

Given an input `foo.jpg`, you get:

- `outputs/foo.html` — open in any browser. Text is editable in place if
  you open via "View Source" or any HTML editor. Images and formulas are
  embedded inline.
- `outputs/foo.json` — structured representation:

```json
{
  "source": "foo.jpg",
  "schema_version": "0.1",
  "pages": [
    {
      "page_number": 1,
      "image_size": [964, 1280],
      "regions": [
        {
          "region_id": "p1_r0",
          "type": "Text",
          "bbox": [40, 80, 920, 160],
          "score": 0.78,
          "content": {
            "text": "Dataset\nSQL Query Builder",
            "script": "english",
            "engine": "trocr",
            "n_lines": 2
          }
        }
      ]
    }
  ]
}
```

## File layout

```
project/
├── pipeline/
│   ├── __init__.py
│   ├── input_handler.py    # image / PDF -> PIL pages
│   ├── preprocess.py       # optional deskew + CLAHE
│   ├── layout.py           # LayoutParser ADE detection
│   ├── line_segment.py     # adaptive threshold + vertical dilation + projection
│   ├── ocr.py              # TrOCR + Tesseract + Pix2Tex with script routing
│   ├── output_html.py      # HTML assembler with base64 image embeds
│   ├── output_json.py      # hierarchical JSON per proposal
│   └── run.py              # entry point
├── outputs/
├── test_data/
├── requirements.txt
└── README.md
```

## Known limitations (be honest in your report)

- PubLayNet (the layout model's training set) targets printed academic papers,
  not handwritten notes. Expect imperfect region boundaries on casual notes.
  Document this in your evaluation section.
- TrOCR-large-handwritten is trained on the IAM dataset (English). Casual
  handwriting that differs from IAM style will yield ~25–35% CER.
- Tesseract Bangla on handwriting is poor (~50%+ CER). It is acceptable
  for v1; fine-tuning is the next step.
- The line segmenter is parameter-tuned for a single class of notes. If your
  test images have very different stroke density, edit `line_segment.py`
  default arguments.

## Next steps after v1 works end-to-end

1. Fine-tune TrOCR on a small set of your own annotated note pages.
2. Replace Tesseract with a fine-tuned BanglaBERT-OCR or a Bangla TrOCR head.
3. Train a layout model on handwritten notes (replace PubLayNet weights).
4. Add per-region confidence calibration and a manual correction UI.
