# Product Image Remover

A simple Streamlit application for removing backgrounds from product images and exporting clean product photos.

## Features

- Upload one or multiple product images
- Automatically remove backgrounds
- Preview processed images
- Download cleaned PNG files with transparent backgrounds
- Batch processing support

## Requirements

- Python 3.10+
- pip

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/product-image-remover.git
cd product-image-remover
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

### Windows

```bash
.venv\Scripts\activate
```

### macOS/Linux

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the App

```bash
streamlit run app.py
```

The application will open in your browser.

## Project Structure

```text
product-image-remover/
│
├── app.py
├── process_images.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── images/
├── output/
└── review/
```

## Git Ignore

Recommended exclusions:

```gitignore
.venv/
__pycache__/
*.pyc
images/
output/
review/
.streamlit/
```

## License

MIT License