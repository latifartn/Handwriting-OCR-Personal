# Handwritten PDF OCR

A local Python application for transcribing scanned or handwritten PDF documents into text files, with optional Excel-oriented workflows.

The project is currently a prototype. It has been tested with sample documents, but its accuracy and performance have **not** been validated against the final internship document set. Results can vary significantly with handwriting, scan quality, language, page layout, and model choice.

## How it works

The main workflow uses a vision-language model (VLM) served locally by [Ollama](https://ollama.com/).

### Default VLM text workflow

```text
PDF file
   |
   v
Render each page to an image (PyMuPDF)
   |
   v
Preserve the page image and encode it as PNG
   |
   v
Phase 1: VLM transcribes the visible page
   |
   v
Phase 2: VLM analyses the page layout and identifies
         label/value pairs
   |
   v
Combine the transcript and any identified pairs
   |
   v
UTF-8 .txt file
```

**Important:** Phase 2 is currently called for every non-blank page in the VLM workflow, including the default `--mode text`. It makes a separate image-analysis request and can noticeably increase processing time. If no reliable pairs are found, the transcript is still saved without the additional section.

### Optional Excel workflows

The script also contains alternative workflows:

- **VLM + Excel:** transcribes each page, performs layout analysis, then uses a text-only Ollama model to extract user-specified columns. The workbook contains a `Data` sheet and a `Raw OCR` sheet; an `Evidence` sheet is added when extracted rows contain evidence.
- **TrOCR + cells:** detects table-like cells and recognises their contents with TrOCR.
- **TrOCR + lines:** splits pages into text lines and recognises them with TrOCR. By default, a text-only Ollama model then organises the recognised lines into the requested columns. Use `--no-llm` to skip that extraction step.

These are optional paths; the default is VLM transcription to `.txt`.

## Features

- Accepts one PDF file or a directory containing PDF files.
- Renders PDF pages locally.
- Uses lossless PNG encoding for VLM input and resizes only pages exceeding the configured maximum side length.
- Connects to a local Ollama server for VLM and text-model inference.
- Produces a readable text transcript for each PDF.
- Can combine transcripts from a batch into one text file.
- Offers optional Excel extraction, evidence output, and TrOCR workflows.
- Can save page images, transcripts, and cell crops for debugging.

## Models

The current script defaults are:

| Purpose | Default model | Used for |
|---|---|---|
| Vision-language model | `qwen2.5vl:7b` | Page transcription and Phase 2 layout analysis |
| Text model | `qwen2.5:7b` | Structured extraction in applicable Excel workflows |
| TrOCR | `microsoft/trocr-base-handwritten` | Optional TrOCR recognition engine |

The VLM model is required for the default workflow. The text model is additionally required for VLM-to-Excel extraction and, unless `--no-llm` is set, TrOCR line-to-Excel extraction. The TrOCR model is downloaded by the Transformers library when that path is first used.

You can override the Ollama model names with `--vlm-model` and `--ollama-model`.

## Requirements

### Core Python dependencies

- Python 3.10 or newer
- PyMuPDF (`pymupdf`) — render PDF pages
- OpenCV (`opencv-python`) — image processing and cell detection
- NumPy (`numpy`) — image arrays
- Pillow (`pillow`) — image handling and PNG encoding
- openpyxl (`openpyxl`) — Excel workbook creation

The current repository does not contain a `requirements.txt`; install the core packages directly as shown below.

### External application

- [Ollama](https://ollama.com/) — required for the default VLM workflow and the applicable extraction workflows.

### Optional TrOCR dependencies

- PyTorch (`torch`)
- Hugging Face Transformers (`transformers`)

Install PyTorch using the instructions appropriate for your operating system and CPU/GPU setup. A CUDA-enabled PyTorch build is optional; the script uses CUDA when PyTorch detects it and otherwise runs TrOCR on the CPU.

## Installation

### 1. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install the core Python packages

```bash
python -m pip install --upgrade pip
python -m pip install pymupdf opencv-python numpy pillow openpyxl
```

### 3. Install and prepare Ollama

Install Ollama from [ollama.com](https://ollama.com/), then pull the default VLM:

```bash
ollama pull qwen2.5vl:7b
```

For VLM-based Excel extraction, also pull the text model:

```bash
ollama pull qwen2.5:7b
```

Start Ollama if it is not already running:

```bash
ollama serve
```

On systems where the Ollama application starts the server automatically, launching the application is sufficient.

Check the locally available models:

```bash
ollama list
```

### 4. (Optional) Install TrOCR dependencies

Install PyTorch for your machine by following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install Transformers:

```bash
python -m pip install transformers
```

The TrOCR model is fetched from Hugging Face the first time it is loaded. An internet connection may therefore be needed for the initial model download.

## Usage

Run commands from the repository directory, with the virtual environment activated.

### 1. Transcribe a single PDF

```bash
python hw_pdf_to_new.py scans/scan.pdf
```

On Windows, this also works:

```powershell
python hw_pdf_to_new.py scans\scan.pdf
```

The transcript is written to:

```text
out/scan.txt
```

### 2. Process every PDF in a directory

```bash
python hw_pdf_to_new.py scans --out-dir out --debug debug
```

The script processes PDF files directly inside the specified directory (it does not recursively search subdirectories). Each PDF produces a corresponding `.txt` file.

### 3. Produce plain text without the header and page separators

```bash
python hw_pdf_to_new.py scans --plain
```

The output contains the page text without the transcript header and page banners.

### 4. Combine a batch into one additional file

```bash
python hw_pdf_to_new.py scans --combine
```

In addition to the individual transcript files, this creates:

```text
out/ALL_TRANSCRIPTS.txt
```

### 5. Run VLM-based structured Excel extraction

Specify the desired column names:

```bash
python hw_pdf_to_new.py scans --mode lines --columns "Name,Address,Date" --out-dir out_excel --debug debug_excel
```

This workflow uses the VLM to transcribe and analyse each page, then uses the text model to extract values for the requested columns. It creates an `.xlsx` workbook for each PDF.

The column names above are examples only. Use the fields required by the actual document-processing task; do not assume that every document contains those fields.

### 6. Run the optional TrOCR cells workflow

Install the optional TrOCR dependencies first:

```bash
python hw_pdf_to_new.py scans --engine trocr --mode cells --out-dir out_cells --debug debug_cells
```

This mode attempts to detect table-like cells and recognises each detected cell with TrOCR.

### 7. Run the optional TrOCR lines workflow

```bash
python hw_pdf_to_new.py scans --engine trocr --mode lines --columns "Name,Address,Date" --out-dir out_lines
```

By default, the recognised lines are sent to the text model for structured extraction. To skip the LLM step and write the recognised lines directly into the workbook:

```bash
python hw_pdf_to_new.py scans --engine trocr --mode lines --no-llm --out-dir out_lines
```

## Output and debugging

### Text output

The default workflow creates one `.txt` file per input PDF. Text files are written as UTF-8 with a byte-order mark (BOM) and Windows-style line endings to improve compatibility with Windows Notepad and non-English characters.

By default, the transcript includes:

- Source PDF name
- Number of pages
- Recognition engine and model
- A page heading for each page
- The recognised text
- Any label/value pairs returned by Phase 2

Use `--plain` to omit the header and page headings.

### Debug output

Pass `--debug` with a directory name:

```bash
python hw_pdf_to_new.py scans/scan.pdf --debug debug
```

For the VLM workflow, the debug directory stores page images and the corresponding page transcripts. The TrOCR cells workflow can also save detected cell crops.

Use these files to identify where a failure occurs:

1. **Rendering/image issue:** the page image is missing, blank, or difficult to read.
2. **Recognition issue:** the page image is readable, but the model transcribes the handwriting incorrectly or omits it.
3. **Extraction issue:** the transcript contains the information, but the Excel extraction does not place it in the expected column.

Debug images and transcripts may contain the same sensitive information as the source documents. Keep them private and out of version control.

## Command-line options

The script accepts the following arguments:

| Argument | Default | Description |
|---|---|---|
| `input` | Required | A PDF file or a directory containing PDF files |
| `--engine` | `vlm` | Recognition engine: `vlm` or `trocr` |
| `--mode` | `text` | `text` for text output; `cells` or `lines` for Excel workflows |
| `--columns` | Empty | Comma-separated Excel column names |
| `--out-dir` | `out` | Output directory |
| `--debug` | Empty | Optional directory for debug artifacts |
| `--dpi` | `300` | PDF rendering resolution |
| `--trocr-model` | `microsoft/trocr-base-handwritten` | Hugging Face TrOCR model |
| `--vlm-model` | `qwen2.5vl:7b` | Ollama VLM model |
| `--vlm-max-side` | `2800` | Maximum page-image side length sent to the VLM |
| `--ollama-model` | `qwen2.5:7b` | Ollama text model for extraction |
| `--ollama-url` | `http://localhost:11434` | Ollama server URL |
| `--no-llm` | Off | Skip the text-model extraction step in TrOCR lines mode |
| `--num-ctx` | `8192` | Ollama context-window setting |
| `--plain` | Off | Write text without the transcript header and page banners |
| `--combine` | Off | Also create `ALL_TRANSCRIPTS.txt` for text-mode batches |

To see the command-line help:

```bash
python hw_pdf_to_new.py --help
```

## Accuracy and limitations

This is a prototype, not a guaranteed or production-grade OCR system.

- Handwriting recognition is model-dependent and can misread digits, dates, names, and other visually similar characters.
- Tables, unusual layouts, low-resolution scans, faint writing, and multi-language documents may reduce accuracy.
- Phase 2 is a separate VLM analysis pass. It may return incomplete or incorrect label/value relationships; treat its output as suggestions that require verification.
- The Excel evidence/validation logic checks whether extracted values are supported by the OCR transcript. It cannot prove that the transcript itself matches the original handwriting.
- A blank or incomplete transcript does not necessarily mean that the PDF is empty; inspect the rendered page image and debug output.

Always compare important extracted values against the original document. Do not use the output as verified data without appropriate human review.

## Development approach

The final document formats, languages, fields, accuracy targets, and performance requirements should be established using representative documents.

A sensible iteration cycle is:

```text
Representative documents
        |
        v
Record recognition/extraction errors
        |
        v
Identify the source of each error
        |
        v
Change one part of the pipeline
        |
        v
Retest against the same examples
        |
        v
Keep or revert the change
```

Avoid optimizing only for artificial test scans that may not resemble the documents the application will eventually process.

## Privacy and data handling

The default VLM workflow sends page images to the configured Ollama server. With the default URL, that server is running on the local machine. The script does not require a cloud OCR API.

However, local processing does not automatically make every environment private. Check the configured Ollama URL and the machine's data-handling policies before processing confidential documents.

- Do not commit real or confidential PDFs to the repository.
- Do not commit generated transcripts, spreadsheets, or debug images.
- Keep sensitive test documents and generated output in local, ignored directories.
- Do not upload confidential documents to public AI services.
- Share documents only through approved university or company channels.

## Project status

**Current status: working prototype; real-document validation is still pending.**

The repository contains the main VLM-to-text workflow and optional Excel/TrOCR paths. The next improvements should be based on representative documents and clearly defined requirements, rather than assumptions about the final document format.
