# BIM DocuCheck AI — Title Block Automation & QA

Automated BIM/CAD PDF title block comparison engine built with **Python, Streamlit, pypdf, OpenCV, OCR, and scikit-learn**.

## Features
- **Batch Multi-PDF QA**: Upload previous approved baseline PDFs (`A, B, C`) and new BIM submissions (`A1, B1, C1`) in bulk.
- **Hybrid Title Block Extraction**:
  - Uses `pypdf` for digital PDF text and spatial coordinates.
  - Uses OpenCV (`cv2`) grid/cell detection to keep extracted fields (`Client`, `Architect`, `Contractors`, `Drawing Title`, `Drawing No.`, `Rev`, `Scale`, `Checked`, `Project`, etc.) strictly within their title-block boxes.
  - Automatically falls back to OCR (Windows built-in WinRT OCR / Tesseract) for scanned PDFs and rasterized title-block boxes.
- **Strict One-to-One Matching**: Pairs previous and new drawings globally 1-to-1 (`scipy.optimize.linear_sum_assignment`) and prevents unrelated drawings from being forced into random matches.
- **Actionable QA Results**: Displays **PASS**, **DIFF**, **UNMATCHED**, and **Manual Confirmation** workflows, along with token-level diff highlights and downloadable CSV reports.

## Project Structure
```text
Automation/
├── frontent.py         # Streamlit UI, batch register, manual confirmation & diff views
├── main.py             # PDF extraction, OpenCV cell detection, OCR, 1-to-1 matching & QA engine
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

## How to Run Locally
1. Create/activate a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the Streamlit app:
   ```bash
   python -m streamlit run frontent.py
   ```
