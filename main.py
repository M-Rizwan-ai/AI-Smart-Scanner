import sys
import os
import tempfile
import time
import numpy as np
import re
import speech_recognition as sr
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QStackedWidget, QTabWidget, QLabel, QTextEdit, QFileDialog, QToolBar, QMessageBox, QDialog,
    QFontComboBox, QSpinBox, QColorDialog, QInputDialog, QScrollArea, QGridLayout, QSlider, QProgressBar, QStatusBar, QSplashScreen, QSizePolicy
)
from PySide6.QtGui import (
    QPixmap, QImage, QAction, QIcon, QFont, QColor, QTextTableFormat,
    QPainter, QPen, QBrush, QPainterPath
)
from PySide6.QtCore import (
    Qt, QThread, QObject, Signal, QTimer, QRect, QSize, QRectF,QUrl
)
from PySide6.QtUiTools import QUiLoader
from functools import partial
import cv2
import easyocr
import pytesseract
from gtts import gTTS
from playsound import playsound
from deep_translator import GoogleTranslator
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from docx import Document
from bs4 import BeautifulSoup
from pyzbar.pyzbar import decode as qr_decode # <<< YEH NAYI LINE ADD KAREIN
import qrcode

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)
class SplashScreen(QSplashScreen):
    def __init__(self):
        # Yaqeeni banayein ke 'scanner_icon.png' aapke project folder mein hai
        pixmap = QPixmap(resource_path("scanner_icon.png"))
        super().__init__(pixmap)
        self.showMessage("Loading Smart Scanner v2...", Qt.AlignBottom | Qt.AlignCenter, Qt.white)

# --- Global Variables ---
reader = None
TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
URDU_FONT_FILE_FOR_PDF = resource_path('NotoNaskhArabicUI-Regular.ttf')

def preprocess_for_tesseract(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary_img = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    return binary_img

# --- Camera Dialog ---
class CameraDialog(QDialog):
    image_captured = Signal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Camera"); self.setMinimumSize(640, 480)
        self.camera_label = QLabel(self); self.capture_button = QPushButton("Capture", self)
        layout = QVBoxLayout(); layout.addWidget(self.camera_label); layout.addWidget(self.capture_button)
        self.setLayout(layout)
        self.capture_button.clicked.connect(self.capture_frame)
        self.capture = None; self.current_frame = None
        self.timer = QTimer(self); self.timer.timeout.connect(self.update_frame)
    def start_camera(self):
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            QMessageBox.critical(self, "Camera Error", "Default camera nahi mil saka."); self.reject(); return
        self.timer.start(30); self.show()
    def update_frame(self):
        ret, frame = self.capture.read()
        if ret:
            self.current_frame = frame
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape; bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.camera_label.setPixmap(QPixmap.fromImage(qt_image).scaled(self.camera_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    def capture_frame(self):
        self.timer.stop()
        if self.capture: self.capture.release()
        self.image_captured.emit(self.current_frame); self.accept()
    def closeEvent(self, event):
        self.timer.stop()
        if self.capture: self.capture.release()
        super().closeEvent(event)

# --- Helper Widget: ClickableLabel ---
class ClickableLabel(QLabel):
    clicked = Signal()
    def __init__(self, *args, **kwargs): super().__init__(*args, **kwargs)
    def mousePressEvent(self, event): self.clicked.emit(); super().mousePressEvent(event)

# --- Helper Widget: CropLabel ---
class CropLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_cropping_enabled = False; self.start_point = None; self.end_point = None; self.crop_rect = None
    def set_cropping(self, enabled):
        self.is_cropping_enabled = enabled
        if enabled: self.setCursor(Qt.CrossCursor)
        else: self.setCursor(Qt.ArrowCursor); self.crop_rect = None; self.update()
    def mousePressEvent(self, event):
        if self.is_cropping_enabled:
            self.start_point = event.position().toPoint(); self.crop_rect = QRect(self.start_point, QSize()); self.update()
        super().mousePressEvent(event)
    def mouseMoveEvent(self, event):
        if self.is_cropping_enabled and self.start_point:
            self.end_point = event.position().toPoint(); self.crop_rect = QRect(self.start_point, self.end_point).normalized(); self.update()
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self, event):
        if self.is_cropping_enabled: self.end_point = event.position().toPoint(); self.update()
        super().mouseReleaseEvent(event)
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.is_cropping_enabled and self.crop_rect:
            painter = QPainter(); painter.begin(self)
            overlay_color = QColor(0, 0, 0, 120); painter.setBrush(overlay_color)
            path = QPainterPath(); path.addRect(QRectF(self.rect())); path.addRect(QRectF(self.crop_rect))
            painter.drawPath(path)
            pen = QPen(Qt.white, 2, Qt.DashLine); painter.setPen(pen); painter.setBrush(Qt.NoBrush)
            painter.drawRect(self.crop_rect)
            painter.end()

# --- Image Editor Dialog ---
class ImageEditorDialog(QDialog):
    image_edited = Signal(object)
    def __init__(self, original_cv_image, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Image Editor"); self.setMinimumSize(800, 600)
        self.original_image = original_cv_image; self.processed_image = original_cv_image.copy()
        self.is_cropping = False
        main_layout = QVBoxLayout(); self.setLayout(main_layout)
        toolbar = QToolBar(); main_layout.addWidget(toolbar)
        self.btn_save = QAction(QIcon.fromTheme("dialog-ok-apply"), "Save & Close", self)
        self.btn_discard = QAction(QIcon.fromTheme("dialog-cancel"), "Discard", self)
        self.btn_rotate = QAction(QIcon.fromTheme("object-rotate-right"), "Rotate", self)
        self.btn_gray = QAction("Grayscale", self); self.btn_bw = QAction("B & W", self)
        self.btn_magic = QAction(QIcon.fromTheme("color-management"), "Magic Filter", self)
        self.btn_start_crop = QAction(QIcon.fromTheme("transform-crop"), "Crop", self)
        self.btn_apply_crop = QAction(QIcon.fromTheme("edit-select-all"), "Apply Crop", self)
        self.btn_apply_crop.setVisible(False)
        toolbar.addAction(self.btn_save); toolbar.addAction(self.btn_discard); toolbar.addSeparator()
        toolbar.addAction(self.btn_rotate); toolbar.addAction(self.btn_gray); toolbar.addAction(self.btn_bw)
        toolbar.addAction(self.btn_magic); toolbar.addSeparator(); toolbar.addAction(self.btn_start_crop); toolbar.addAction(self.btn_apply_crop)
        self.image_label = CropLabel(); self.image_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.image_label, 1)
        self.controls_widget = QWidget()
        controls_layout = QHBoxLayout(self.controls_widget)
        self.brightness_slider = QSlider(Qt.Horizontal); self.brightness_slider.setRange(-100, 100); self.brightness_slider.setValue(0)
        self.contrast_slider = QSlider(Qt.Horizontal); self.contrast_slider.setRange(5, 30); self.contrast_slider.setValue(10)
        controls_layout.addWidget(QLabel("Brightness:")); controls_layout.addWidget(self.brightness_slider)
        controls_layout.addWidget(QLabel("Contrast:")); controls_layout.addWidget(self.contrast_slider)
        main_layout.addWidget(self.controls_widget)
        self.btn_save.triggered.connect(self.save_and_close); self.btn_discard.triggered.connect(self.reject)
        self.btn_rotate.triggered.connect(self.rotate_image); self.btn_gray.triggered.connect(lambda: self.apply_filter("gray"))
        self.btn_bw.triggered.connect(lambda: self.apply_filter("bw")); self.btn_magic.triggered.connect(lambda: self.apply_filter("magic"))
        self.btn_start_crop.triggered.connect(self.toggle_crop_mode); self.btn_apply_crop.triggered.connect(self.apply_crop)
        self.brightness_slider.valueChanged.connect(self.update_brightness_contrast)
        self.contrast_slider.valueChanged.connect(self.update_brightness_contrast)
        self.display_cv_image(self.processed_image)
    def display_cv_image(self, cv_image):
        if cv_image is None: return
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB); h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_image).scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    def rotate_image(self):
        self.processed_image = cv2.rotate(self.processed_image, cv2.ROTATE_90_CLOCKWISE)
        self.update_brightness_contrast()
    def apply_filter(self, filter_type):
        image_to_filter = self.original_image.copy()
        if filter_type == "gray":
            gray = cv2.cvtColor(image_to_filter, cv2.COLOR_BGR2GRAY)
            self.processed_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif filter_type == "bw":
            gray = cv2.cvtColor(image_to_filter, cv2.COLOR_BGR2GRAY)
            _, bw_image = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            self.processed_image = cv2.cvtColor(bw_image, cv2.COLOR_GRAY2BGR)
        elif filter_type == "magic":
            lab = cv2.cvtColor(image_to_filter, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl,a,b))
            self.processed_image = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        self.update_brightness_contrast()
    def update_brightness_contrast(self):
        brightness = self.brightness_slider.value(); contrast = self.contrast_slider.value() / 10.0
        adjusted_image = cv2.convertScaleAbs(self.processed_image, alpha=contrast, beta=brightness)
        self.display_cv_image(adjusted_image)
    def toggle_crop_mode(self):
        is_cropping = not self.image_label.is_cropping_enabled
        self.image_label.set_cropping(is_cropping)
        self.btn_apply_crop.setVisible(is_cropping)
        self.controls_widget.setEnabled(not is_cropping)
        self.btn_rotate.setEnabled(not is_cropping); self.btn_gray.setEnabled(not is_cropping)
        self.btn_bw.setEnabled(not is_cropping); self.btn_magic.setEnabled(not is_cropping)
    def apply_crop(self):
        if not self.image_label.crop_rect or not self.image_label.pixmap():
            return
        label_size = self.image_label.size()
        pixmap_size = self.image_label.pixmap().size()
        original_size = self.processed_image.shape # (height, width, channels)
        offset_x = (label_size.width() - pixmap_size.width()) / 2
        offset_y = (label_size.height() - pixmap_size.height()) / 2
        selection_rect = self.image_label.crop_rect
        pixmap_x = selection_rect.x() - offset_x
        pixmap_y = selection_rect.y() - offset_y

        # Original image aur pixmap ke darmiyan scale ratio nikalen
        x_ratio = original_size[1] / pixmap_size.width()
        y_ratio = original_size[0] / pixmap_size.height()
        final_x = int(pixmap_x * x_ratio)
        final_y = int(pixmap_y * y_ratio)
        final_w = int(selection_rect.width() * x_ratio)
        final_h = int(selection_rect.height() * y_ratio)
        final_x = max(0, final_x)
        final_y = max(0, final_y)

        if final_x + final_w > original_size[1]:
            final_w = original_size[1] - final_x
        if final_y + final_h > original_size[0]:
            final_h = original_size[0] - final_y
        if final_w <= 0 or final_h <= 0:
            self.toggle_crop_mode() # Sirf cropping mode band kar dein
            return
        self.processed_image = self.processed_image[final_y : final_y + final_h, final_x : final_x + final_w]
        self.toggle_crop_mode()
        self.display_cv_image(self.processed_image) # Cropped image dikhayein
    def save_and_close(self):
        brightness = self.brightness_slider.value(); contrast = self.contrast_slider.value() / 10.0
        final_image = cv2.convertScaleAbs(self.processed_image, alpha=contrast, beta=brightness)
        self.image_edited.emit(final_image); self.accept()
class DictationDialog(QDialog):
    stopped = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Listening...")
        # Isay ek normal dialog banayein jo parent ke upar rahe
        self.setWindowFlags(Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint)
        self.setFixedSize(300, 200)
        self.setModal(True) # Isay modal banayein taake user peechay click na kar sake

        layout = QVBoxLayout(self)
        self.status_label = QLabel("Connecting...")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 16px;")

        # Aapke paas agar mic_icon.png hai to istemal karein
        mic_icon_label = QLabel()
        try:
            mic_pixmap = QPixmap(resource_path("mic_icon.png"))
            mic_icon_label.setPixmap(mic_pixmap.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception:
            mic_icon_label.setText("🎤") # Agar icon na ho to emoji
            mic_icon_label.setStyleSheet("font-size: 48px;")
        mic_icon_label.setAlignment(Qt.AlignCenter)
        
        # Close Button (Stop ka kaam karega)
        self.stop_button = QPushButton("Stop Dictation")
        self.stop_button.clicked.connect(self.stop_clicked)
        
        layout.addWidget(self.status_label)
        layout.addWidget(mic_icon_label)
        layout.addWidget(self.stop_button)

    def stop_clicked(self):
        self.status_label.setText("Stopping...")
        self.stop_button.setEnabled(False)
        self.stopped.emit()
        # Hum isay yahan se close nahi karenge, balkeh parent se karwayenge
class OcrWorker(QObject):
    finished = Signal(str, str)

    def __init__(self, image_data, ocr_engine='EasyOCR', scan_mode='ocr'):
        super().__init__()
        self.image_data = image_data
        self.ocr_engine = ocr_engine
        self.scan_mode = scan_mode

    def run(self):
        try:
            if self.scan_mode == 'qr':
                qr_results = qr_decode(self.image_data)
                if not qr_results:
                    self.finished.emit("Is tasveer mein koi QR code nahi mila.", "qr")
                    return
                qr_data = "\n".join([res.data.decode('utf-8') for res in qr_results])
                self.finished.emit(qr_data, "qr")
                return

            global reader
            if reader is None:
                reader = easyocr.Reader(['en', 'ur'], gpu=False, model_storage_directory=resource_path('model'))
            
            results = reader.readtext(self.image_data, paragraph=False, detail=1)
            if not results:
                full_text = ""
            else:
                results.sort(key=lambda r: (r[0][0][1], r[0][0][0]))
                lines = []
                current_line = []
                last_y = results[0][0][0][1]
                for (bbox, text, prob) in results:
                    top_y = bbox[0][1]
                    height = bbox[2][1] - top_y
                    if top_y > last_y + (height * 0.5):
                        if current_line:
                            current_line.sort(key=lambda item: item[0][0][0])
                            lines.append(" ".join([item[1] for item in current_line]))
                        if top_y > last_y + (height * 1.5):
                            lines.append("")
                        current_line = [(bbox, text)]
                    else:
                        current_line.append((bbox, text))
                    last_y = top_y
                if current_line:
                    current_line.sort(key=lambda item: item[0][0][0])
                    lines.append(" ".join([item[1] for item in current_line]))
                full_text = "\n".join(lines)
            
            if not full_text.strip():
                full_text = "Is tasveer mein koi text nahi mila."
            self.finished.emit(full_text, 'ocr')

        except Exception as e:
            self.finished.emit(f"OCR Error: {e}", "error")
class AutoCropWorker(QObject):
    finished = Signal(object)
    def __init__(self, image_data): 
        super().__init__()
        self.image_data = image_data

    def run(self):
        try:
            image = self.image_data.copy()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(blurred, 75, 200) # Threshholds ko thora behtar kiya gaya hai

            # Sab se baray contours dhoondein
            contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                raise ValueError("No contours found")

            # Contours ko area ke hisab se sort karein aur sirf top 5 ko check karein
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
            screenCnt = None

            # Top 5 contours mein se pehla 4-sided contour dhoondein
            for c in contours:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) == 4:
                    screenCnt = approx
                    break

            # Agar koi 4-sided contour nahi mila, to original image wapas bhej dein
            if screenCnt is None:
                print("Could not find a 4-sided contour.")
                self.finished.emit(self.image_data)
                return

            # --- Sab se Ahem Hissa: Safety Check ---
            pts = screenCnt.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]

            # Naye document ki width aur height calculate karein
            (tl, tr, br, bl) = rect
            widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            maxHeight = max(int(heightA), int(heightB))
            
            # Agar width ya height bohat kam hai, to original image wapas bhej dein
            if maxWidth < 20 or maxHeight < 20:
                print("Detected contour is too small. Returning original image.")
                self.finished.emit(self.image_data)
                return
            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")
            
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
            
            self.finished.emit(warped)

        except Exception as e:
            print(f"Auto-crop failed with error: {e}")
            self.finished.emit(self.image_data) # Kisi bhi error ki surat mein original image wapas bhej dein

class TranslateWorker(QObject):
    finished = Signal(str)
    def __init__(self, text, target_lang='en'): super().__init__(); self.text = text; self.target_lang = target_lang
    def run(self):
        try:
            translated = GoogleTranslator(source='auto', target=self.target_lang).translate(self.text)
            self.finished.emit(translated)
        except Exception as e: self.finished.emit(f"Translation Error: {e}\n(Internet check karein)")

class SpeakWorker(QObject):
    finished = Signal(str)
    # Behtar error handling ke liye ek alag signal
    error = Signal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text
        self.player = None
        self.audio_output = None
        self._temp_path = ""

    def run(self):
        try:
            # Har baar ek unique naam se temporary file banayein
            self._temp_path = os.path.join(tempfile.gettempdir(), f"temp_speech_{time.time()}.mp3")
            
            is_urdu = bool(re.search('[\u0600-\u06FF]', self.text))
            lang_code = 'ur' if is_urdu else 'en'
            
            # Google Text-to-Speech se audio file banayein
            tts = gTTS(text=self.text, lang=lang_code, slow=False)
            tts.save(self._temp_path)

            # Ab QMediaPlayer se audio play karein
            self.audio_output = QAudioOutput()
            self.player = QMediaPlayer()
            self.player.setAudioOutput(self.audio_output)
            
            # Signals connect karein taake humein pata chale jab playback rukay ya error aaye
            self.player.playbackStateChanged.connect(self.handle_state_changed)
            self.player.errorOccurred.connect(self.handle_error)

            # Audio file ko player mein load karein aur play karein
            self.player.setSource(QUrl.fromLocalFile(self._temp_path))
            self.player.play() # Yeh foran agay barh jata hai, code ko block nahi karta

        except Exception as e:
            # Agar internet nahi hai ya gTTS mein masla hai
            self.error.emit(f"Speech Error: {e}\n(Internet connection check karein)")

    def handle_state_changed(self, state):
        # Yeh function tab call hoga jab audio ya to poora chal jaye ya stop() se roka jaye
        if state == QMediaPlayer.PlaybackState.StoppedState:
            self.cleanup()
            self.finished.emit("Done")
            
    def handle_error(self, error):
        self.error.emit(f"Playback Error: {self.player.errorString()}")
        self.cleanup()

    def stop(self):
        # Yeh function bahar se (Stop button se) call hoga
        if self.player and self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.stop() # Player ko foran roko
        else:
            # Agar player play nahi ho raha tha, to bhi ahtiyatan cleanup kardo
            self.cleanup()
            self.finished.emit("Cancelled")

    def cleanup(self):
        # Jo temporary audio file banayi thi, usay delete kar dein
        if self._temp_path and os.path.exists(self._temp_path):
            try:
                # Player ko release karein taake file delete ho sakay
                if self.player:
                    self.player.setSource(QUrl())
                os.remove(self._temp_path)
                self._temp_path = ""
            except OSError as e:
                print(f"Error removing temp file: {e}")
# --- GUI Classes ---
class ClickableLabel(QLabel):
    clicked = Signal()
    def __init__(self, *args, **kwargs): super().__init__(*args, **kwargs)
    def mousePressEvent(self, event): self.clicked.emit(); super().mousePressEvent(event)

class ScannerPage(QWidget):
    def __init__(self, manager, main_window):
        super().__init__(); self.manager = manager; self.main_window = main_window; self.current_cv_image = None; self.current_filepath = None
        self.ocr_engine = 'EasyOCR'
        self.thread = None
        self.worker = None
        self.is_task_running = False
        self.task_cancelled = False
        main_layout = QVBoxLayout(); self.setLayout(main_layout)
        toolbar = QToolBar(); toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon); main_layout.addWidget(toolbar)
        self.btn_back = QAction(QIcon(resource_path("back_icon.png")), "Back to Home", self)
        self.btn_camera = QAction(QIcon(resource_path("camera_icon.png")), "Camera", self)
        self.btn_select = QAction(QIcon(resource_path("select_icon.png")), "Select Image", self)
        self.btn_autocrop = QAction(QIcon(resource_path("autocrop_icon.png")), "Auto-Crop", self)
        self.btn_convert = QAction(QIcon(resource_path("convert_icon.png")), "Convert", self)
        self.btn_translate = QAction(QIcon(resource_path("translate_icon.png")), "Translate", self)
        self.btn_speak = QAction(QIcon(resource_path("speaker_icon.png")), "Speak", self)
        self.btn_scan_qr = QAction(QIcon(resource_path("qr_code_icon.png")), "Scan QR Code", self)
        self.btn_toggle_engine = QAction(f"Engine: {self.ocr_engine}", self)
        self.btn_copy = QAction(QIcon(resource_path("copy_icon.png")), "Copy", self)
        self.btn_save_pdf = QAction(QIcon(resource_path("save_icon.png")), "Save PDF", self)
        self.btn_stop_task = QAction(QIcon(resource_path("stop_icon.png")), "Stop", self)
        self.btn_stop_task.setVisible(False)
        self.btn_help = QAction(QIcon(resource_path("help_icon.png")), "Help", self)
        toolbar.addAction(self.btn_back); toolbar.addSeparator()
        toolbar.addAction(self.btn_camera); toolbar.addAction(self.btn_select); toolbar.addAction(self.btn_autocrop)
        toolbar.addAction(self.btn_convert); toolbar.addAction(self.btn_scan_qr); toolbar.addAction(self.btn_translate); toolbar.addAction(self.btn_speak); toolbar.addAction(self.btn_toggle_engine) 
        toolbar.addSeparator(); toolbar.addAction(self.btn_copy); toolbar.addAction(self.btn_save_pdf); toolbar.addSeparator(); toolbar.addAction(self.btn_stop_task); toolbar.addAction(self.btn_help)
        content_layout = QHBoxLayout()
        image_container_widget = QWidget()
        image_layout = QVBoxLayout(image_container_widget)
        image_layout.setContentsMargins(0,0,0,0)
        self.image_preview = ClickableLabel("Tasveer yahan nazar aayegi")
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setToolTip("Tasveer ko edit karne ke liye click karein")
        self.image_preview.setMinimumSize(400, 300) # Preview area ka kam se kam size
        self.image_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.btn_edit_image = QPushButton(QIcon.fromTheme("document-edit"), " Edit Image")
        self.btn_edit_image.setVisible(False)
        self.btn_edit_image.clicked.connect(self.open_image_editor)
        # Button ka size chota karein
        self.btn_edit_image.setFixedWidth(150)
        image_layout.addStretch(1)
        image_layout.addWidget(self.image_preview)
        image_layout.addWidget(self.btn_edit_image, 0, Qt.AlignCenter)
        image_layout.addStretch(1)

        self.text_output = QTextEdit()
        content_layout.addWidget(image_container_widget, 1)
        content_layout.addWidget(self.text_output, 1)
        main_layout.addLayout(content_layout)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0); self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)
        self.btn_back.triggered.connect(self.go_to_home)
        self.image_preview.clicked.connect(self.open_image_editor)
        self.btn_camera.triggered.connect(self.open_camera); self.btn_select.triggered.connect(self.select_image)
        self.btn_convert.triggered.connect(self.start_ocr_conversion)
        self.btn_translate.triggered.connect(self.show_translation_popup); self.btn_speak.triggered.connect(self.start_text_to_speech)
        self.btn_copy.triggered.connect(self.copy_text); self.btn_toggle_engine.triggered.connect(self.toggle_ocr_engine); self.btn_save_pdf.triggered.connect(self.save_as_pdf)
        self.btn_help.triggered.connect(self.show_help)
        self.btn_scan_qr.triggered.connect(self.start_qr_scan)
        self.btn_stop_task.triggered.connect(self.stop_current_task)
        self.btn_autocrop.triggered.connect(self.start_auto_crop)
    def go_to_home(self): self.manager.setCurrentWidget(self.manager.home_page)
    def start_auto_crop(self):
        """Auto-Crop worker ko shuru karta hai."""
        if self.current_cv_image is None:
            self.show_message("Error", "Pehle 'Select Image' se tasveer chunein.")
            return
        
        self.text_output.setText("Automatically cropping the document...")
        self.progress_bar.setVisible(True)
        self.run_worker(AutoCropWorker(self.current_cv_image), self.handle_autocrop_result)

    def handle_autocrop_result(self, cropped_image):
        """Auto-crop ka result handle karta hai."""
        self.progress_bar.setVisible(False)
        self.enable_toolbar_buttons()
        self.text_output.clear()

        if cropped_image is not None:
            self.show_message("Success", "Auto-cropping complete!")
            # Main image ko cropped image se update karein
            self.current_cv_image = cropped_image
            self.display_cv_image(self.current_cv_image)
        else:
            self.show_message("Error", "Could not auto-crop the image.")
    def start_qr_scan(self):
        if self.current_cv_image is None: self.show_message("Error", "Pehle 'Select Image' se tasveer chunein."); return
        self.text_output.setText("Scanning for QR Code...")
        self.progress_bar.setVisible(True)
        self.run_worker(OcrWorker(self.current_cv_image, scan_mode='qr'), self.handle_ocr_result)
    def open_camera(self):
        dialog = CameraDialog(self); dialog.image_captured.connect(self.handle_camera_capture); dialog.start_camera()
    def handle_camera_capture(self, captured_cv_image):
        if captured_cv_image is not None:
            self.current_cv_image = captured_cv_image; self.display_cv_image(captured_cv_image); self.text_output.clear()
            save_dir = os.path.join(os.path.expanduser("~"), "AI_Scanner_Captures")
            if not os.path.exists(save_dir): os.makedirs(save_dir)
            self.current_filepath = os.path.join(save_dir, f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(self.current_filepath, captured_cv_image)
            self.text_output.setReadOnly(True)
            self.btn_edit_image.setVisible(True)
    def select_image(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Image Files (*.png *.jpg *.jpeg)")
        if filepath:
            self.current_filepath = filepath; self.current_cv_image = cv2.imread(filepath)
            self.display_cv_image(self.current_cv_image); self.text_output.clear()
            self.text_output.setReadOnly(True)
            self.btn_edit_image.setVisible(True)
    def display_cv_image(self, cv_image):
        if cv_image is None: return
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape; bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.image_preview.setPixmap(QPixmap.fromImage(qt_image).scaled(self.image_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    def copy_text(self):
        text = self.text_output.toPlainText()
        if text: QApplication.clipboard().setText(text); self.show_message("Copied", "Text clipboard par copy ho gaya hai.")
    def save_as_pdf(self):
        text = self.text_output.toPlainText()
        if not text: self.show_message("Error", "PDF save karne ke liye koi text nahi hai."); return
        filepath, _ = QFileDialog.getSaveFileName(self, "Save PDF", "", "PDF Files (*.pdf)")
        if filepath:
            if not filepath.lower().endswith('.pdf'): filepath += '.pdf'
            try:
                if os.path.exists(URDU_FONT_FILE_FOR_PDF):
                    pdfmetrics.registerFont(TTFont('UrduFont', URDU_FONT_FILE_FOR_PDF)); font_to_use = "UrduFont"
                else: font_to_use = "Helvetica"
                c = canvas.Canvas(filepath, pagesize=letter)
                text_object = c.beginText(); text_object.setTextOrigin(50, 750); text_object.setFont(font_to_use, 12)
                for line in text.split('\n'): text_object.textLine(line)
                c.drawText(text_object); c.save()
                self.show_message("Success", f"PDF file yahan save ho gayi hai:\n{filepath}")
            except Exception as e: self.show_message("Error", f"PDF save karne mein error: {e}")
    def show_translation_popup(self):
        text = self.text_output.toPlainText()
        if not text.strip(): self.show_message("Error", "Translate karne ke liye koi text nahi hai."); return
        popup = QMessageBox(self); popup.setWindowTitle("Translate to?"); popup.setText("Aap text ko kis zaban mein translate karna chahte hain?")
        btn_english = popup.addButton("English", QMessageBox.ActionRole); btn_urdu = popup.addButton("Urdu", QMessageBox.ActionRole)
        popup.addButton("Cancel", QMessageBox.RejectRole); popup.exec()
        if popup.clickedButton() == btn_english: self.start_translation('en')
        elif popup.clickedButton() == btn_urdu: self.start_translation('ur')
    def start_ocr_conversion(self):
        if self.is_task_running:
           self.show_message("Busy", "Pichla kaam abhi chal raha hai. Baraye meharbani intezar farmayein.")
           return
        
        if self.current_cv_image is None:
            self.show_message("Error", "Pehle 'Select Image' se tasveer chunein.")
            return

        self.is_task_running = True
        self.task_cancelled = False # Naye task ke liye cancel flag reset karein
        self.text_output.setText(f"AI model ({self.ocr_engine}) is loading, wait...")
        self.progress_bar.setVisible(True)
        self.main_window.show_progress_bar()
        self.disable_toolbar_buttons()
        self.run_worker(OcrWorker(self.current_cv_image, self.ocr_engine), self.handle_ocr_result)
    def start_translation(self, target_lang):
        text = self.text_output.toPlainText(); self.text_output.setText(f"Translating to {target_lang}...")
        self.progress_bar.setVisible(True); self.run_worker(TranslateWorker(text, target_lang=target_lang), self.handle_translation_result)
    def start_text_to_speech(self):
        text = self.text_output.toPlainText()
        if not text.strip(): self.show_message("Error", "Sunane ke liye koi text nahi hai."); return
        self.progress_bar.setVisible(True); self.run_worker(SpeakWorker(text), self.handle_speech_result)
    def run_worker(self, worker_instance, slot_function):
        self.thread = QThread()
        self.worker = worker_instance
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)

        self.worker.finished.connect(slot_function)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

        self.thread.start()
        self.disable_toolbar_buttons()
    def handle_ocr_result(self, text, scan_type):
        # Faisla karne se pehle "cancelled" ki state ko ek local variable mein save kar lein
        was_cancelled = self.task_cancelled
        self.is_task_running = False
        self.task_cancelled = False

        # UI ko reset karein
        self.progress_bar.setVisible(False)
        self.main_window.hide_progress_bar()
        self.enable_toolbar_buttons()
        self.text_output.setReadOnly(False)
        if was_cancelled:
          self.text_output.append("\n--- Task Successfully Cancelled by User ---")
        else:
          # Agar task poora hua tha, to result dikhayein
          self.text_output.setText(text)
    def handle_translation_result(self, text): self.text_output.setText(text); self.progress_bar.setVisible(False); self.enable_toolbar_buttons()
    def handle_speech_result(self, status):
        if "Error" in status: self.show_message("Error", status)
        self.progress_bar.setVisible(False); self.enable_toolbar_buttons()
    def enable_toolbar_buttons(self): self.findChild(QToolBar).setEnabled(True)
    def show_message(self, title, message):
        msg_box = QMessageBox(self); msg_box.setWindowTitle(title); msg_box.setText(message); msg_box.exec()
    def open_image_editor(self):
        if self.current_cv_image is None: self.show_message("Error", "Edit karne ke liye koi tasveer nahi hai."); return
        editor_dialog = ImageEditorDialog(self.current_cv_image, self)
        editor_dialog.image_edited.connect(self.handle_image_edited)
        editor_dialog.exec()
    def handle_image_edited(self, edited_image):
        self.current_cv_image = edited_image; self.display_cv_image(edited_image)
    def toggle_ocr_engine(self):
        if self.ocr_engine == 'EasyOCR': self.ocr_engine = 'Tesseract'
        else: self.ocr_engine = 'EasyOCR'
        self.btn_toggle_engine.setText(f"Engine: {self.ocr_engine}")
        self.show_message("Engine Changed", f"OCR Engine is now set to {self.ocr_engine}.")
    
    def stop_current_task(self):
        if hasattr(self, 'thread') and self.thread.isRunning():
            self.task_cancelled = True # Universal cancellation flag
            self.text_output.append("\n\n--- Task Cancelled by User ---")
            self.text_output.append("\n\n--- Stop task is in process please wait... ---")
            if hasattr(self.worker, 'stop') and callable(self.worker.stop):
                self.worker.stop() # Worker ko foran rukne ka command bhejein
            else:
                self.thread.quit()
            self.enable_toolbar_buttons()
            
            self.progress_bar.setVisible(False)
            self.main_window.hide_progress_bar()

    def enable_toolbar_buttons(self):
        """Sare buttons ko wapas chalu (enable) karta hai."""
        toolbar = self.findChild(QToolBar)
        if toolbar:
            # Har action ko ek ek karke enable karein
            for action in toolbar.actions():
                action.setEnabled(True)
        # Stop button ko chupayein
        self.btn_stop_task.setVisible(False)

    def disable_toolbar_buttons(self):
        toolbar = self.findChild(QToolBar)
        if toolbar:
            for action in toolbar.actions():
                if action != self.btn_stop_task:
                    action.setEnabled(False)
        self.btn_stop_task.setVisible(True)
        self.btn_stop_task.setEnabled(True)
    def show_help(self):
        help_text = """
        <h2>Scanner Page Help</h2>
        <p>Is screen ka maqsad tasveeron se text nikalna hai.</p>
        <ul>
            <li><b>Back:</b> Home Page par wapas jane ke liye.</li>
            <li><b>Camera:</b> Computer ke webcam se tasveer lene ke liye.</li>
            <li><b>Select Image:</b> Computer se tasveer select karne ke liye.</li>
            <li><b>Auto-Crop:</b> Tasveer mein se document ko dhoond kar seedha karta hai.</li>
            <li><b>Convert:</b> Tasveer se text nikal kar right side par dikhata hai.</li>
            <li><b>Engine Toggle:</b> OCR ke liye EasyOCR aur Tesseract ke darmiyan switch karein.</li>
            <li><b>Translate:</b> Nikale gaye text ko English/Urdu mein translate karta hai.</li>
            <li><b>Suno (Speak):</b> Text ko parh kar sunata hai.</li>
            <li><b>Copy:</b> Text ko clipboard par copy karta hai.</li>
            <li><b>Save PDF:</b> Text ko PDF file mein save karta hai.</li>
            <li><b>Image par Click:</b> Tasveer par click karne se <b>Image Editor</b> khulta hai.</li>
        </ul>
        """
        QMessageBox.information(self, "Help - Scanner Page", help_text)

class DocumentPage(QWidget):
    def __init__(self, manager, main_window):
        super().__init__(); self.manager = manager; self.main_window = main_window; self.image_paths = []
        main_layout = QVBoxLayout(); self.setLayout(main_layout)
        toolbar = QToolBar(); toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon); main_layout.addWidget(toolbar)
        self.btn_back = QAction(QIcon(resource_path("back_icon.png")), "Back", self)
        self.btn_add_images = QAction(QIcon(resource_path("select_icon.png")), "Add Images", self)
        self.btn_camera = QAction(QIcon(resource_path("camera_icon.png")), "Camera", self)
        self.btn_create_pdf = QAction(QIcon(resource_path("save_icon.png")), "Create PDF", self)
        self.btn_help_doc = QAction(QIcon(resource_path("help_icon.png")), "Help", self)
        toolbar.addAction(self.btn_back); toolbar.addSeparator(); toolbar.addAction(self.btn_camera)
        toolbar.addAction(self.btn_add_images); toolbar.addSeparator(); toolbar.addAction(self.btn_create_pdf)
        toolbar.addSeparator(); toolbar.addAction(self.btn_help_doc)
        scroll_area = QScrollArea(); scroll_area.setWidgetResizable(True); main_layout.addWidget(scroll_area)
        container = QWidget(); self.grid_layout = QGridLayout(container); scroll_area.setWidget(container)
        self.btn_back.triggered.connect(self.go_to_home); self.btn_add_images.triggered.connect(self.add_images_from_file)
        self.btn_camera.triggered.connect(self.open_camera); self.btn_create_pdf.triggered.connect(self.create_pdf)
        self.btn_help_doc.triggered.connect(self.show_help)
    def go_to_home(self): self.manager.setCurrentWidget(self.manager.home_page)
    def show_help(self):
        help_text = """
        <h2>Document Page Help</h2>
        <p>Is screen ka maqsad bohat si tasveeron ko mila kar ek PDF file banana hai.</p>
        <ul>
            <li><b>Add Images:</b> Apne computer se ek ya ek se zyada tasveerein chunein.</li>
            <li><b>Camera:</b> Webcam se nayi tasveer le kar document mein shamil karein.</li>
            <li><b>Create PDF:</b> Tamam shamil ki gayi tasveeron ko tarteeb mein ek PDF file bana dega.</li>
            <li><b>Tasveer par Click:</b> Kisi bhi tasveer par click karke usay <b>Image Editor</b> mein khol sakte hain.</li>
        </ul>
        """
        QMessageBox.information(self, "Help - Document Page", help_text)
    def add_images_from_file(self):
        filepaths, _ = QFileDialog.getOpenFileNames(self, "Select Images", "", "Image Files (*.png *.jpg *.jpeg)")
        if filepaths:
            for path in filepaths: self.add_image_to_grid(path)
    def open_camera(self):
        dialog = CameraDialog(self); dialog.image_captured.connect(self.handle_camera_capture)
        dialog.start_camera()
    def handle_camera_capture(self, captured_cv_image):
        if captured_cv_image is not None:
            save_dir = os.path.join(os.path.expanduser("~"), "AI_Scanner_Captures")
            if not os.path.exists(save_dir): os.makedirs(save_dir)
            filepath = os.path.join(save_dir, f"doc_capture_{time.strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(filepath, captured_cv_image)
            self.add_image_to_grid(filepath)
    def add_image_to_grid(self, path):
        if path in self.image_paths:
            return
        self.image_paths.append(path)

        # 1. Container
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(5, 5, 5, 5)
        # --- SPACING KAM KAREIN ---
        container_layout.setSpacing(3) # Button aur image ke darmiyan gap kam karein

        # 2. Thumbnail
        thumbnail = ClickableLabel()
        thumbnail.setPixmap(QPixmap(path).scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        thumbnail.setFixedSize(150, 150)
        thumbnail.setAlignment(Qt.AlignCenter)
        thumbnail.setStyleSheet("border: 1px solid #CCCCCC; border-radius: 4px;")
        thumbnail.setToolTip("Is image ko edit karne ke liye click karein")
        btn_edit = QPushButton(QIcon.fromTheme("document-edit"), " Edit")
        btn_edit.setFixedWidth(140) # Width ko thumbnail se thora kam rakhein
        thumbnail.clicked.connect(partial(self.open_image_editor, path))
        btn_edit.clicked.connect(partial(self.open_image_editor, path))
        # 4. Widgets ko layout mein daalein
        container_layout.addWidget(thumbnail)
        container_layout.addWidget(btn_edit, 0, Qt.AlignCenter) # Center mein rakhein

        # 5. Grid mein container daalein
        count = self.grid_layout.count()
        row = count // 4
        col = count % 4
        self.grid_layout.addWidget(container, row, col, Qt.AlignTop)
    def open_image_editor(self, image_path):
        original_image = cv2.imread(image_path)
        if original_image is None:
            self.show_message("Error", f"Tasveer load nahi ho saki:\n{image_path}"); return
        editor_dialog = ImageEditorDialog(original_image, self)
        editor_dialog.image_edited.connect(lambda edited_img, p=image_path: self.handle_image_edited(edited_img, p))
        editor_dialog.exec()
    def handle_image_edited(self, edited_image, image_path):
        try:
            cv2.imwrite(image_path, edited_image); self.refresh_grid()
        except Exception as e:
            self.show_message("Error", f"Image save karne mein error:\n{e}")
    def refresh_grid(self):
        for i in reversed(range(self.grid_layout.count())): 
            widget = self.grid_layout.itemAt(i).widget()
            if widget is not None: widget.setParent(None)
        paths_copy = self.image_paths[:]; self.image_paths.clear()
        for path in paths_copy: self.add_image_to_grid(path)
    def create_pdf(self):
        if not self.image_paths: self.show_message("Error", "PDF banane ke liye koi image maujood nahi hai."); return
        filepath, _ = QFileDialog.getSaveFileName(self, "Save PDF", "", "PDF Files (*.pdf)")
        if filepath:
            if not filepath.lower().endswith('.pdf'): filepath += '.pdf'
            try:
                c = canvas.Canvas(filepath, pagesize=letter); width, height = letter
                for path in self.image_paths:
                    c.drawImage(path, 50, 50, width-100, height-100, preserveAspectRatio=True, anchor='c')
                    c.showPage()
                c.save()
                self.show_message("Success", f"PDF file yahan save ho gayi hai:\n{filepath}")
            except Exception as e:
                self.show_message("Error", f"PDF banane mein error: {e}")
    def show_message(self, title, message):
        msg_box = QMessageBox(self); msg_box.setWindowTitle(title); msg_box.setText(message); msg_box.exec()

class WordProcessorPage(QWidget):
    text_recognized = Signal(str)
    def __init__(self, manager, main_window):
        super().__init__(); self.manager = manager; self.main_window = main_window
        main_layout = QVBoxLayout(); self.setLayout(main_layout)
        ribbon = QTabWidget(); main_layout.addWidget(ribbon)
        home_tab = QWidget(); home_layout = QHBoxLayout(home_tab)
        home_toolbar = QToolBar(); home_toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon); home_layout.addWidget(home_toolbar); home_layout.addStretch()
        insert_tab = QWidget(); insert_layout = QHBoxLayout(insert_tab)
        insert_toolbar = QToolBar(); insert_toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon); insert_layout.addWidget(insert_toolbar); insert_layout.addStretch()
        ribbon.addTab(home_tab, "Home"); ribbon.addTab(insert_tab, "Insert")
        page_canvas = QWidget(); page_layout = QHBoxLayout(page_canvas)
        page_layout.addStretch()
        self.editor = QTextEdit(); self.editor.setObjectName("word_page_editor"); self.editor.setFixedWidth(800)
        page_layout.addWidget(self.editor); page_layout.addStretch()
        main_layout.addWidget(page_canvas, 1)
        self.btn_back = QAction(QIcon(resource_path("back_icon.png")), "Back", self)
        self.btn_save = QAction(QIcon(resource_path("save_icon.png")), "Save", self)
        self.btn_open = QAction(QIcon(resource_path("select_icon.png")), "Open", self)
        self.btn_bold = QAction(QIcon.fromTheme("format-text-bold"), "Bold", self)
        self.btn_italic = QAction(QIcon.fromTheme("format-text-italic"), "Italic", self)
        self.btn_underline = QAction(QIcon.fromTheme("format-text-underline"), "Underline", self)
        self.font_combo = QFontComboBox(self)
        self.font_size_spinbox = QSpinBox(self)
        self.font_size_spinbox.setRange(8, 100); self.font_size_spinbox.setValue(12)
        self.btn_color = QAction(QIcon.fromTheme("format-text-color"), "Text Color", self)
        self.btn_align_left = QAction(QIcon.fromTheme("format-justify-left"), "Align Left", self)
        self.btn_align_center = QAction(QIcon.fromTheme("format-justify-center"), "Align Center", self)
        self.btn_align_right = QAction(QIcon.fromTheme("format-justify-right"), "Align Right", self)
        self.btn_create_qr = QAction(QIcon(resource_path("qr_code_icon.png")), "Create QR Code", self)
        self.btn_dictate = QAction(QIcon(resource_path("mic_icon.png")), "Mic", self)
        home_toolbar.addAction(self.btn_back); home_toolbar.addAction(self.btn_open); home_toolbar.addAction(self.btn_save); home_toolbar.addSeparator()
        home_toolbar.addAction(self.btn_bold); home_toolbar.addAction(self.btn_italic); home_toolbar.addAction(self.btn_underline)
        home_toolbar.addSeparator(); home_toolbar.addWidget(self.font_combo); home_toolbar.addWidget(self.font_size_spinbox)
        home_toolbar.addSeparator(); home_toolbar.addAction(self.btn_color)
        home_toolbar.addAction(self.btn_align_left); home_toolbar.addAction(self.btn_align_center); home_toolbar.addAction(self.btn_align_right); home_toolbar.addSeparator() # Ek line add karein
        home_toolbar.addAction(self.btn_dictate)
        self.btn_insert_image = QAction(QIcon.fromTheme("insert-image"), "Insert Image", self)
        self.btn_insert_table = QAction(QIcon.fromTheme("insert-table"), "Insert Table", self)
        self.btn_help_editor = QAction(QIcon(resource_path("help_icon.png")), "Help", self)
        insert_toolbar.addAction(self.btn_insert_image); insert_toolbar.addAction(self.btn_insert_table)
        insert_toolbar.addSeparator(); insert_toolbar.addAction(self.btn_help_editor)
        insert_toolbar.addAction(self.btn_create_qr)
        self.btn_back.triggered.connect(self.go_to_home); self.btn_open.triggered.connect(self.open_word_file); self.btn_save.triggered.connect(self.show_save_popup)
        self.btn_bold.triggered.connect(self.make_bold); self.btn_italic.triggered.connect(self.make_italic)
        self.btn_underline.triggered.connect(self.make_underline); self.font_combo.currentFontChanged.connect(self.change_font)
        self.font_size_spinbox.valueChanged.connect(self.change_font_size); self.btn_color.triggered.connect(self.change_text_color)
        self.btn_align_left.triggered.connect(self.align_left); self.btn_align_center.triggered.connect(self.align_center)
        self.btn_align_right.triggered.connect(self.align_right); self.btn_insert_image.triggered.connect(self.insert_image)
        self.btn_insert_table.triggered.connect(self.insert_table); self.editor.currentCharFormatChanged.connect(self.update_format)
        self.btn_help_editor.triggered.connect(self.show_help)
        self.btn_create_qr.triggered.connect(self.create_qr_code)
        self.btn_dictate.triggered.connect(self.start_dictation)
        self.text_recognized.connect(self.update_editor_with_text)
    def go_to_home(self): self.manager.setCurrentWidget(self.manager.home_page)
    def start_dictation(self):
        self.btn_dictate.setEnabled(False)
        self.r = sr.Recognizer()
        self.mic = sr.Microphone()

        self.r.pause_threshold = 1.5 

        self.r.dynamic_energy_threshold = True 

        # Library ke background listener ko start karein
        self.stop_listening_callback = self.r.listen_in_background(self.mic, self._recognition_callback)
        
        # Dialog banayein aur usay dikhayein
        self.dictation_dialog = DictationDialog(self.main_window)
        self.dictation_dialog.stopped.connect(self.stop_dictation)
        self.dictation_dialog.show()
        self.dictation_dialog.status_label.setText("Listening...")
    def _recognition_callback(self, recognizer, audio):
        """
        Yeh function background thread se call hota hai.
        Yeh direct UI update nahi kar sakta, isliye signal bhejta hai.
        """
        try:
            text = recognizer.recognize_google(audio)
            # Signal bhejein taake main thread UI update kare
            self.text_recognized.emit(text)
        except (sr.UnknownValueError, sr.RequestError):
            pass # Agar samajh na aaye to khamosh rahein
    def update_editor_with_text(self, text):
        """Yeh function main thread mein chalta hai aur editor ko update karta hai."""
        self.editor.textCursor().insertText(text.capitalize() + ". ")
    def stop_dictation(self):
        """Dictation ko foran aur mehfooz tareeqe se band karta hai."""
        if hasattr(self, 'stop_listening_callback'):
            self.stop_listening_callback(wait_for_stop=False) # Foran stop karein
            
        self.dictation_dialog.close()
        self.btn_dictate.setEnabled(True)
    def create_qr_code(self):
        text = self.editor.textCursor().selectedText()
        if not text.strip():
            self.show_message("Info", "QR Code banane ke liye pehle text select karein.")
            return

        try:
            # QR Code banayein aur usay temporary file mein save karein
            qr_img = qrcode.make(text)
            temp_path = os.path.join(tempfile.gettempdir(), "temp_qr.png")
            qr_img.save(temp_path)
            
            # Editor mein image insert karein
            cursor = self.editor.textCursor()
            cursor.insertImage(temp_path)
        except Exception as e:
            self.show_message("Error", f"QR Code banane mein error:\n{e}")
    def open_word_file(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Open Word Document", "", "Word Files (*.docx)")
        if filepath:
            try:
                doc = Document(filepath); full_text = []
                for para in doc.paragraphs: full_text.append(para.text)
                self.editor.setText("\n".join(full_text))
                self.show_message("Success", "Document loaded successfully.")
            except Exception as e:
                self.show_message("Error", f"Could not open file:\n{e}")
    def show_help(self):
        help_text = """
        <h2>Rich Text Editor Help</h2>
        <p>Yeh ek professional text editor hai.</p>
        <p><b>Home Tab:</b></p>
        <ul>
            <li><b>B, I, U:</b> Text ko Bold, Italic, ya Underline karne ke liye.</li>
            <li><b>Font Dropdown:</b> Apne computer se koi bhi font select karein.</li>
            <li><b>Number Box:</b> Font ka size tabdeel karein.</li>
            <li><b>Text Color:</b> Text ka rang tabdeel karein.</li>
            <li><b>Alignment Buttons:</b> Text ko left, center, ya right align karein.</li>
        </ul>
        <p><b>Insert Tab:</b></p>
        <ul>
            <li><b>Insert Image:</b> Document mein tasveer shamil karein.</li>
            <li><b>Insert Table:</b> Document mein table shamil karein.</li>
        </ul>
        """
        QMessageBox.information(self, "Help - Text Editor", help_text)
    def update_format(self):
        char_format = self.editor.currentCharFormat(); font = char_format.font()
        self.font_combo.setCurrentFont(font); point_size = char_format.fontPointSize()
        if point_size > 0: self.font_size_spinbox.setValue(int(point_size))
    def make_bold(self): self.editor.setFontWeight(QFont.Bold if self.editor.fontWeight() != QFont.Bold else QFont.Normal)
    def make_italic(self): self.editor.setFontItalic(not self.editor.fontItalic())
    def make_underline(self): self.editor.setFontUnderline(not self.editor.fontUnderline())
    def change_font(self, font): self.editor.setCurrentFont(font)
    def change_font_size(self, size): self.editor.setFontPointSize(size)
    def change_text_color(self):
        color = QColorDialog.getColor();
        if color.isValid(): self.editor.setTextColor(color)
    def align_left(self): self.editor.setAlignment(Qt.AlignLeft)
    def align_center(self): self.editor.setAlignment(Qt.AlignCenter)
    def align_right(self): self.editor.setAlignment(Qt.AlignRight)
    def insert_image(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Select Image", "", "Image Files (*.png *.jpg *.jpeg)")
        if filepath: self.editor.textCursor().insertImage(filepath)
    def insert_table(self):
        rows, ok1 = QInputDialog.getInt(self, "Insert Table", "Enter number of rows:", 3)
        if not ok1 or rows <= 0: return
        
        cols, ok2 = QInputDialog.getInt(self, "Insert Table", "Enter number of columns:", 3)
        if not ok2 or cols <= 0: return
        html = "<table border='1' style='border-color: #888888; border-collapse: collapse;'>"
        for r in range(rows):
            html += "<tr>"
            for c in range(cols):
                # Har cell mein thori padding aur ek non-breaking space dalein
                html += "<td style='padding: 5px; border: 1px solid #888888;'>&nbsp;</td>"
            html += "</tr>"
        html += "</table>"
        cursor = self.editor.textCursor()
        cursor.insertHtml(html)
    def show_save_popup(self):
        popup = QMessageBox(self); popup.setWindowTitle("Save Document")
        popup.setText("Aap document ko kis format mein save karna chahte hain?")
        btn_docx = popup.addButton("Word (.docx)", QMessageBox.ActionRole)
        btn_pdf = popup.addButton("PDF (.pdf)", QMessageBox.ActionRole)
        btn_html = popup.addButton("Web Page (.html)", QMessageBox.ActionRole) # Naya Option
        popup.addButton("Cancel", QMessageBox.RejectRole); popup.exec()
        if popup.clickedButton() == btn_docx: self.save_file('docx')
        elif popup.clickedButton() == btn_pdf: self.save_file('pdf')
        elif popup.clickedButton() == btn_html: self.save_file('html') # Naya connection

    def save_file(self, file_format):
        if file_format == 'html':
            content = self.editor.toHtml()
        else:
            content = self.editor.toPlainText()
        if not content.strip(): self.show_message("Error", "Save karne ke liye koi content nahi hai."); return
        filter_str = f"{file_format.upper()} Files (*.{file_format})"
        filepath, _ = QFileDialog.getSaveFileName(self, f"Save {file_format.upper()}", "", filter_str)
        if filepath:
            if file_format == 'docx': self.save_as_docx(filepath, content)
            elif file_format == 'pdf': self.save_as_pdf(filepath, content)
            elif file_format == 'html': self.save_as_html(filepath, content)
    def save_as_docx(self, path, text):
        if not path.lower().endswith('.docx'): path += '.docx'
        doc = Document(); doc.add_paragraph(text); doc.save(path)
        self.show_message("Success", f"File saved to:\n{path}")
    def save_as_pdf(self, path, text):
        if not path.lower().endswith('.pdf'): path += '.pdf'
        try:
            if os.path.exists(URDU_FONT_FILE_FOR_PDF):
                pdfmetrics.registerFont(TTFont('UrduFont', URDU_FONT_FILE_FOR_PDF)); font_to_use = "UrduFont"
            else: font_to_use = "Helvetica"
            c = canvas.Canvas(path, pagesize=letter)
            text_object = c.beginText(); text_object.setTextOrigin(50, 750); text_object.setFont(font_to_use, 12)
            for line in text.split('\n'): text_object.textLine(line)
            c.drawText(text_object); c.save()
            self.show_message("Success", f"File saved to:\n{path}")
        except Exception as e: self.show_message("Error", f"PDF save karne mein error: {e}")
    def save_as_html(self, path, content):
        if not path.lower().endswith('.html'): path += '.html'
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            self.show_message("Success", f"File saved to:\n{path}")
        except Exception as e:
            self.show_message("Error", f"HTML file save karne mein error:\n{e}")
    def show_message(self, title, message):
        msg_box = QMessageBox(self); msg_box.setWindowTitle(title); msg_box.setText(message); msg_box.exec()

class HomePage(QWidget):
    def __init__(self, manager, main_window):
        super().__init__()
        self.manager = manager
        self.main_window = main_window

        # Main layout ko Grid Layout banayein
        main_layout = QGridLayout(self)
        self.setLayout(main_layout)

        # --- Title with Icon ---
        title_widget = QWidget()
        title_layout = QHBoxLayout(title_widget)
        icon_label = QLabel()
        pixmap = QPixmap(resource_path("scanner_icon.png"))
        icon_label.setPixmap(pixmap.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        title_label = QLabel("AI Smart Scanner")
        title_label.setStyleSheet("font-size: 24pt; font-weight: bold;")
        title_layout.addStretch()
        title_layout.addWidget(icon_label)
        title_layout.addWidget(title_label)
        title_layout.addStretch()

        # --- Buttons ---
        btn_to_document = QPushButton(QIcon.fromTheme("document-new"), " Create Document from Images")
        btn_to_scanner = QPushButton(QIcon(resource_path("scanner_icon.png")), " Extract Text from Image")
        btn_to_editor = QPushButton(QIcon.fromTheme("document-edit"), " Rich Text Editor")
        btn_exit = QPushButton(QIcon.fromTheme("application-exit"), " Exit")

        # Buttons ka style
        button_style = "QPushButton { min-height: 80px; font-size: 14px; }"
        btn_to_document.setStyleSheet(button_style)
        btn_to_scanner.setStyleSheet(button_style)
        btn_to_editor.setStyleSheet(button_style)
        btn_exit.setStyleSheet(button_style)

        main_layout.addWidget(title_widget, 0, 1, 1, 2)

        # Ab buttons ko grid ke center mein (column 1 aur 2 mein) rakhein
        main_layout.addWidget(btn_to_document, 1, 1)
        main_layout.addWidget(btn_to_scanner, 1, 2)
        main_layout.addWidget(btn_to_editor, 2, 1)
        main_layout.addWidget(btn_exit, 2, 2)
        main_layout.setColumnStretch(0, 1) # Left side ki khali jagah
        main_layout.setColumnStretch(3, 1) # Right side ki khali jagah

        # Rows ke darmiyan space
        main_layout.setRowStretch(0, 1)
        main_layout.setRowStretch(3, 1)

        # --- Connections ---
        btn_to_document.clicked.connect(self.go_to_document)
        btn_to_scanner.clicked.connect(self.go_to_scanner)
        btn_to_editor.clicked.connect(self.go_to_editor)
        btn_exit.clicked.connect(QApplication.instance().quit)

    def go_to_document(self): self.manager.setCurrentWidget(self.manager.document_page)
    def go_to_scanner(self): self.manager.setCurrentWidget(self.manager.scanner_page)
    def go_to_editor(self): self.manager.setCurrentWidget(self.manager.editor_page)

class WindowManager(QStackedWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.home_page = HomePage(self, self.main_window)
        self.scanner_page = ScannerPage(self, self.main_window) 
        self.editor_page = WordProcessorPage(self, self.main_window)
        self.document_page = DocumentPage(self, self.main_window)
        self.addWidget(self.home_page)
        self.addWidget(self.scanner_page)
        self.addWidget(self.editor_page)
        self.addWidget(self.document_page)
        self.setCurrentWidget(self.home_page)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Scanner v2")
        self.setWindowIcon(QIcon(resource_path("scanner_icon.png")))
        self.resize(1024, 768)
        
        self.manager = WindowManager(self)
        self.setCentralWidget(self.manager)

        self._create_menu_bar()
        
        # --- NAYI BEHTARI: Status Bar mein Progress Bar ---
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0) # Hamesha chalta rahega
        self.progress_bar.setVisible(False) # Shuru mein chupa hoga
        self.progress_bar.setFixedWidth(200) # Ek makhsoos size
        
        # Progress bar ko status bar ke right side par add karein
        self.status_bar.addPermanentWidget(self.progress_bar)
        self.status_bar.showMessage("Welcome to Smart Scanner v2!", 5000)

    def show_progress_bar(self):
        self.progress_bar.setVisible(True)

    def hide_progress_bar(self):
        self.progress_bar.setVisible(False)
    def _create_menu_bar(self):
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("&File")
        exit_action = QAction(QIcon.fromTheme("application-exit"), "Exit", self)
        exit_action.triggered.connect(QApplication.instance().quit)
        file_menu.addAction(exit_action)
        help_menu = menu_bar.addMenu("&Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about_dialog)
        help_menu.addAction(about_action)

    def show_about_dialog(self):
        about_text = "<b>AI Smart Scanner v2.0</b><p>Created with Python and PySide6.Created by Muhammad-Rizwan</p>"
        QMessageBox.about(self, "About Smart Scanner", about_text)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Step 1: Splash Screen Banayein aur Dikhayein
    splash = SplashScreen()
    splash.show()
    
    # Step 2: Naya Blue Theme (QSS)
    word_style_sheet = """
        /* --- General Window and Dialog Background --- */
        QMainWindow, QDialog, QStackedWidget > QWidget { 
            background-color: #FFFFFF; /* White Background */
        }
        
        /* --- Toolbar (Scanner Page, Editor Page) --- */
        QToolBar { 
            background-color: #F0F0F0; /* Light Gray for toolbar area */
            border-bottom: 1px solid #D1D1D1; 
            padding: 2px;
            spacing: 5px; /* Buttons ke darmiyan space */
        }
        QToolBar QToolButton { 
            color: #1B365D; /* Navy Text */
            background-color: transparent; 
            border: none; 
            padding: 8px; 
            margin: 1px;
            border-radius: 4px;
        }
        QToolBar QToolButton:hover { 
            background-color: #E5E5E5; /* Hover pe halka gray */
        }
        QToolBar QToolButton:pressed { 
            background-color: #D5D5D5; 
        }
        QToolBar::separator { 
            width: 1px;
            background-color: #C0C0C0;
            margin-left: 5px;
            margin-right: 5px;
        }

        /* --- Home Page Title and Buttons --- */
        HomePage QLabel#title_label { /* Sirf title label ko target karein */
            color: #1B365D; /* Navy Text */
        }
        HomePage QPushButton {
            background-color: #FFFFFF; 
            color: #1B365D; /* Navy Text */
            border: 1px solid #BEBEBE;
            padding: 12px; 
            font-size: 14px;
            font-weight: bold;
            border-radius: 5px;
        }
        HomePage QPushButton:hover { 
            background-color: #F5F8FB; /* Navy ka halka shade */
            border-color: #1B365D; /* Navy Border */
        }
        
        /* --- Other Widgets --- */
        QLabel { 
            color: #1B365D; /* Navy Text */
            background-color: transparent; 
        }
        QTextEdit { 
            background-color: #FFFFFF; 
            color: #000000;
            border: 1px solid #D1D1D1;
        }
        QProgressBar {
            border: 1px solid #BEBEBE;
            border-radius: 3px;
            text-align: center;
        }
        QProgressBar::chunk {
            background-color: #1B365D; /* Navy Progress Bar */
        }
        QStatusBar {
            color: #1B365D;
        }
    """
    app.setStyleSheet(word_style_sheet)
    
    # Step 3: Main Window ko background mein load karein
    window = MainWindow()
    QTimer.singleShot(3000, lambda: splash.finish(window))
    QTimer.singleShot(3000, window.show)
    
    sys.exit(app.exec())