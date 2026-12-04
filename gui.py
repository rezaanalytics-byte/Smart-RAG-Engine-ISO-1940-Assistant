import os
os.environ["OLLAMA_HOST"] = "http://localhost:11434"
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"

import sys
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QLabel, QFileDialog, QProgressBar, QFrame,
    QTabWidget, QMenu
)
from PyQt6.QtGui import QFont, QKeySequence, QShortcut, QAction
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from rag_engine import RAGEngine


class LoadFileWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, engine, file_path):
        super().__init__()
        self.engine = engine
        self.file_path = file_path

    def run(self):
        try:
            self.engine.load_and_build(self.file_path, self.progress.emit)
            self.finished.emit(True, "✅ پایگاه دانش با موفقیت ساخته شد!")
        except Exception as e:
            self.finished.emit(False, f"❌ خطا: {str(e)}")


class AskWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(str, str)
    error = pyqtSignal(str)

    def __init__(self, engine, question):
        super().__init__()
        self.engine = engine
        self.question = question

    def run(self):
        try:
            docs = self.engine.get_debug_info(self.question)
            debug_text = ""
            for i, doc in enumerate(docs):
                debug_text += f"--- تکه {i+1} ---\n{doc.page_content[:400]}\n\n"

            answer = self.engine.ask(self.question, self.progress.emit)
            self.finished.emit(answer, debug_text)
        except Exception as e:
            self.error.emit(f"❌ خطا: {str(e)}")


class RAGMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.engine = RAGEngine()
        self.file_loaded = False
        self.init_ui()
        self.setup_shortcuts()

    def init_ui(self):
        self.setWindowTitle("🧠 سیستم پرسش هوشمند از اسناد مهندسی")
        self.resize(1200, 850)

        self.setStyleSheet("""
            QMainWindow { background-color: #D4E8D0; }
            QWidget { background-color: #D4E8D0; color: #1a1a1a; }
            QLabel { color: #1565C0; font-weight: bold; }
            QTextEdit {
                background-color: #FFFFFF;
                border: 2px solid #1976D2;
                border-radius: 8px;
                padding: 10px;
                font-size: 14pt;
                color: #1a1a1a;
                selection-background-color: #BBDEFB;
            }
            QPushButton {
                background-color: #1976D2;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-size: 13pt;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #1565C0; }
            QPushButton:pressed { background-color: #0D47A1; }
            QPushButton:disabled { background-color: #90CAF9; }
            QProgressBar {
                border: 2px solid #1976D2;
                border-radius: 5px;
                text-align: center;
                background-color: #FFFFFF;
                font-size: 11pt;
            }
            QProgressBar::chunk { background-color: #1976D2; border-radius: 3px; }
            QTabWidget::pane { border: 2px solid #1976D2; border-radius: 8px; background: #FFFFFF; }
            QTabBar::tab {
                background: #A5D6A7; color: #1a1a1a;
                padding: 8px 20px; font-size: 12pt; font-weight: bold;
                border-top-left-radius: 6px; border-top-right-radius: 6px;
            }
            QTabBar::tab:selected { background: #1976D2; color: white; }
            QMenu {
                background-color: #FFFFFF;
                border: 2px solid #1976D2;
                border-radius: 5px;
                padding: 5px;
            }
            QMenu::item { padding: 8px 25px; border-radius: 3px; }
            QMenu::item:selected { background-color: #1976D2; color: white; }
        """)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(25, 20, 25, 20)
        layout.setSpacing(12)

        title = QLabel("🧠 سیستم پرسش هوشمند از اسناد مهندسی")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont("Segoe UI", 22, QFont.Weight.Bold))
        title.setStyleSheet("color: #0D47A1;")
        layout.addWidget(title)

        subtitle = QLabel("مخصوص مهندسین - بر پایه RAG و Ollama")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setFont(QFont("Segoe UI", 11))
        subtitle.setStyleSheet("color: #2E7D32;")
        layout.addWidget(subtitle)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #1976D2;")
        layout.addWidget(sep)

        # ✅ بخش انتخاب فایل/پوشه با دو دکمه
        file_layout = QHBoxLayout()
        self.file_label = QLabel("📂 هیچ فایلی انتخاب نشده است")
        self.file_label.setFont(QFont("Segoe UI", 12))
        self.file_label.setWordWrap(True)
        file_layout.addWidget(self.file_label, 1)

        self.btn_select_file = QPushButton("📁 انتخاب فایل PDF")
        self.btn_select_file.setFont(QFont("Segoe UI", 12))
        self.btn_select_file.clicked.connect(self.select_file)
        file_layout.addWidget(self.btn_select_file)

        # ✅ دکمه جدید: انتخاب پوشه
        self.btn_select_folder = QPushButton("📂 انتخاب پوشه")
        self.btn_select_folder.setFont(QFont("Segoe UI", 12))
        self.btn_select_folder.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 24px;
                font-size: 13pt;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #388E3C; }
            QPushButton:pressed { background-color: #2E7D32; }
            QPushButton:disabled { background-color: #A5D6A7; }
        """)
        self.btn_select_folder.clicked.connect(self.select_folder)
        file_layout.addWidget(self.btn_select_folder)

        layout.addLayout(file_layout)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setFont(QFont("Segoe UI", 11))
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        q_label = QLabel("❓ سوال خود را بنویسید (فارسی یا انگلیسی):")
        q_label.setFont(QFont("Segoe UI", 13))
        layout.addWidget(q_label)

        self.question_input = QTextEdit()
        self.question_input.setPlaceholderText("مثال: درجه بالانس برای پمپ ها چقدر است؟")
        self.question_input.setMaximumHeight(80)
        self.question_input.setFont(QFont("Segoe UI", 13))
        self.setup_context_menu(self.question_input)
        layout.addWidget(self.question_input)

        btn_layout = QHBoxLayout()
        self.btn_ask = QPushButton("🚀 پرسش از سند")
        self.btn_ask.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        self.btn_ask.setMinimumHeight(50)
        self.btn_ask.clicked.connect(self.ask_question)
        self.btn_ask.setEnabled(False)
        btn_layout.addWidget(self.btn_ask)

        self.btn_copy_question = QPushButton("📋 کپی سوال")
        self.btn_copy_question.setFont(QFont("Segoe UI", 12))
        self.btn_copy_question.setMinimumHeight(50)
        self.btn_copy_question.clicked.connect(self.copy_question)
        self.btn_copy_question.setEnabled(False)
        btn_layout.addWidget(self.btn_copy_question)

        self.btn_clear_question = QPushButton("🗑️ پاک کردن")
        self.btn_clear_question.setFont(QFont("Segoe UI", 12))
        self.btn_clear_question.setMinimumHeight(50)
        self.btn_clear_question.clicked.connect(self.clear_question)
        self.btn_clear_question.setEnabled(False)
        btn_layout.addWidget(self.btn_clear_question)

        layout.addLayout(btn_layout)

        self.tabs = QTabWidget()
        self.tabs.setFont(QFont("Segoe UI", 12))

        self.answer_output = QTextEdit()
        self.answer_output.setReadOnly(True)
        self.answer_output.setPlaceholderText("پاسخ هوشمند در اینجا نمایش داده می‌شود...")
        self.answer_output.setFont(QFont("Segoe UI", 13))
        self.setup_context_menu(self.answer_output)
        self.tabs.addTab(self.answer_output, "💡 پاسخ")

        self.debug_output = QTextEdit()
        self.debug_output.setReadOnly(True)
        self.debug_output.setPlaceholderText("تکه‌های پیدا شده از سند در اینجا نمایش داده می‌شود...")
        self.debug_output.setFont(QFont("Consolas", 10))
        self.debug_output.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.setup_context_menu(self.debug_output)
        self.tabs.addTab(self.debug_output, "🔍 دیباگ")

        layout.addWidget(self.tabs)

        btn_copy_answer = QPushButton("📋 کپی پاسخ")
        btn_copy_answer.setFont(QFont("Segoe UI", 12))
        btn_copy_answer.clicked.connect(self.copy_answer)
        layout.addWidget(btn_copy_answer)

        footer = QLabel("طراحی شده برای مهندس رضا | Powered by Qwen 2.5 + ChromaDB")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setFont(QFont("Segoe UI", 9))
        footer.setStyleSheet("color: #666;")
        layout.addWidget(footer)

    def setup_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+C"), self).activated.connect(self.copy_selected)
        QShortcut(QKeySequence("Ctrl+V"), self).activated.connect(self.paste_text)
        QShortcut(QKeySequence("Ctrl+X"), self).activated.connect(self.cut_selected)
        QShortcut(QKeySequence("Ctrl+A"), self).activated.connect(self.select_all_text)

    def setup_context_menu(self, text_edit):
        text_edit.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        text_edit.customContextMenuRequested.connect(
            lambda pos, te=text_edit: self.show_context_menu(te, pos)
        )

    def show_context_menu(self, text_edit, pos):
        menu = QMenu(self)
        menu.addAction("📋 کپی", lambda: text_edit.copy())
        if not text_edit.isReadOnly():
            menu.addAction("📌 پیست", lambda: text_edit.paste())
            menu.addAction("✂️ برش", lambda: text_edit.cut())
        menu.addSeparator()
        menu.addAction("✅ انتخاب همه", lambda: text_edit.selectAll())
        menu.exec(text_edit.mapToGlobal(pos))

    def copy_selected(self):
        w = QApplication.focusWidget()
        if isinstance(w, QTextEdit): w.copy()

    def paste_text(self):
        w = QApplication.focusWidget()
        if isinstance(w, QTextEdit) and not w.isReadOnly(): w.paste()

    def cut_selected(self):
        w = QApplication.focusWidget()
        if isinstance(w, QTextEdit) and not w.isReadOnly(): w.cut()

    def select_all_text(self):
        w = QApplication.focusWidget()
        if isinstance(w, QTextEdit): w.selectAll()

    def copy_question(self):
        t = self.question_input.toPlainText()
        if t: QApplication.clipboard().setText(t)

    def clear_question(self):
        self.question_input.clear()
        self.question_input.setFocus()

    def copy_answer(self):
        t = self.answer_output.toPlainText()
        if t: QApplication.clipboard().setText(t)

    # ✅ متد جدید: انتخاب پوشه
    def select_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "انتخاب پوشه حاوی PDF")
        if not folder_path:
            return
        self.file_label.setText(f"📂 پوشه: {os.path.basename(folder_path)}")
        self._start_loading(folder_path)

    def select_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "انتخاب فایل PDF", "", "PDF Files (*.pdf)")
        if not file_path:
            return
        self.file_label.setText(f"📂 {os.path.basename(file_path)}")
        self._start_loading(file_path)

    def _start_loading(self, path):
        """تابع مشترک برای بارگذاری فایل یا پوشه"""
        self.btn_select_file.setEnabled(False)
        self.btn_select_folder.setEnabled(False)
        self.btn_ask.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setText("⏳ در حال پردازش...")
        self.worker = LoadFileWorker(self.engine, path)
        self.worker.progress.connect(self.update_status)
        self.worker.finished.connect(self.on_file_loaded)
        self.worker.start()

    def update_status(self, message):
        self.status_label.setText(message)

    def on_file_loaded(self, success, message):
        self.progress_bar.setVisible(False)
        self.btn_select_file.setEnabled(True)
        self.btn_select_folder.setEnabled(True)
        self.status_label.setText(message)
        if success:
            self.file_loaded = True
            self.btn_ask.setEnabled(True)
            self.btn_copy_question.setEnabled(True)
            self.btn_clear_question.setEnabled(True)
            self.status_label.setStyleSheet("color: #2E7D32; font-weight: bold;")
        else:
            self.file_loaded = False
            self.status_label.setStyleSheet("color: #C62828; font-weight: bold;")

    def ask_question(self):
        question = self.question_input.toPlainText().strip()
        if not question:
            self.answer_output.setText("⚠️ لطفاً سوالی بنویسید.")
            return
        if not self.file_loaded:
            self.answer_output.setText("⚠️ ابتدا باید یک فایل یا پوشه PDF بارگذاری کنید.")
            return
        self.btn_ask.setEnabled(False)
        self.btn_select_file.setEnabled(False)
        self.btn_select_folder.setEnabled(False)
        self.answer_output.setText("⏳ در حال پردازش...")
        self.progress_bar.setVisible(True)
        self.ask_worker = AskWorker(self.engine, question)
        self.ask_worker.progress.connect(self.update_status)
        self.ask_worker.finished.connect(self.on_answer_ready)
        self.ask_worker.error.connect(self.on_answer_error)
        self.ask_worker.start()

    def on_answer_ready(self, answer, debug_text):
        self.progress_bar.setVisible(False)
        self.btn_ask.setEnabled(True)
        self.btn_select_file.setEnabled(True)
        self.btn_select_folder.setEnabled(True)
        self.answer_output.setText(answer)
        self.debug_output.setText(debug_text)
        self.tabs.setCurrentIndex(0)
        self.status_label.setText("✅ پاسخ آماده است.")
        self.status_label.setStyleSheet("color: #2E7D32; font-weight: bold;")

    def on_answer_error(self, error_msg):
        self.progress_bar.setVisible(False)
        self.btn_ask.setEnabled(True)
        self.btn_select_file.setEnabled(True)
        self.btn_select_folder.setEnabled(True)
        self.answer_output.setText(error_msg)
        self.status_label.setStyleSheet("color: #C62828; font-weight: bold;")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = RAGMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()