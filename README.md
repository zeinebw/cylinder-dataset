# Gas Cylinder Detection: Prototype Dataset

A small YOLO dataset for detecting pressurized gas cylinders, with a labeling guideline and a Python script that checks the dataset automatically.

- 23 images: 17 train, 6 val
- 14 images with cylinders (67 boxes) and 9 negative images
- One class: `0 = gas_cylinder`

## Requirements

- Python 3.9 or newer
- Pillow and PyYAML (installed from `requirements.txt`)

## Quick start

Open a terminal in the project folder (the one that contains `validate_dataset.py`).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe validate_dataset.py
```

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python validate_dataset.py
