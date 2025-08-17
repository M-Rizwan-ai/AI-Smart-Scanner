# AI Smart Scanner

A feature-rich desktop utility built with Python and PySide6 to streamline the entire document digitization workflow. This application serves as an all-in-one solution for scanning, editing, text extraction (OCR), and document creation.

![AI Smart Scanner Screenshot](link_to_your_screenshot.png)
*(Yahan apne app ka ek acha sa screenshot daalein)*

## Features

* **Multi-Engine OCR:** Supports both **EasyOCR** and **Tesseract** for high-accuracy text extraction from images, with support for English and Urdu.
* **Responsive UI:** Built with a non-blocking interface using **multithreading (QThread)** to ensure the app never freezes during heavy tasks.
* **Image Editor:** A comprehensive built-in editor to crop, rotate, apply filters (Grayscale, B&W, Magic Filter), and adjust brightness/contrast before OCR.
* **Rich Text Editor:** A Microsoft Word-style editor for creating and formatting documents with features like:
    * Text styling (bold, italic, underline, color, fonts)
    * Speech-to-Text Dictation
    * Ability to insert images and tables
* **Multi-Format Support:** Save your final documents as **PDF**, **DOCX**, or **HTML**.
* **Document Management:** Create a single, multi-page PDF from multiple images.
* **QR Code Suite:** Generate QR codes from text and scan QR codes from images.

## Technologies Used

* **Language:** Python
* **GUI Framework:** PySide6 (Qt for Python)
* **Image Processing:** OpenCV
* **OCR Engines:** EasyOCR, Pytesseract
* **Document Generation:** ReportLab (for PDF), python-docx (for DOCX)
* **Other Libraries:** SpeechRecognition, gTTS, DeepTranslator, PyZbar

## Setup & Installation

To run this project locally, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YourUsername/AI-Smart-Scanner.git](https://github.com/YourUsername/AI-Smart-Scanner.git)
    cd AI-Smart-Scanner
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```

3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This project also requires Tesseract OCR engine to be installed on your system.*

4.  **Run the application:**
    ```bash
    python main.py
    ```

## Screenshots

*(Yahan apne app ke 2-3 aur screenshots daalein)*

![Scanner Page](link_to_scanner_page.png)
![Editor Page](link_to_editor_page.png)