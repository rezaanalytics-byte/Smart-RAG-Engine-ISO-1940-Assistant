<div align="center">

# 🧠 Smart RAG Engine - ISO 1940 Assistant
### AI-Powered Question Answering for Mechanical Balancing Standards
### دستیار هوشمند پرسش‌وجو برای استانداردهای بالانس مکانیکی

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-orange.svg)](https://riverbankcomputing.com/software/pyqt/)

</div>

---

## 🇬🇧 English Version

### 📖 Overview

**Smart RAG Engine** is an intelligent Retrieval-Augmented Generation (RAG) system for querying **ISO 1940** mechanical balancing standards. Engineers can ask technical questions about rotor balancing in **English and Persian**, receiving precise, context-aware answers backed by official standards.

### ✨ Key Features

- 📚 **Multi-Document Support**: Process multiple PDFs simultaneously (ISO 1940-1 & 1940-2)
- 🌐 **Bilingual Queries**: Ask questions in English or Persian (Farsi)
- 📊 **Smart Table Extraction**: Automatically extracts and understands tables from PDFs
- 🔢 **Engineering Calculations**: Performs precise calculations (U_per, G grade, Ω)
- 🎯 **No Hallucination**: Honest NOT_FOUND detection when information is unavailable
- ⚡ **Fast Retrieval**: Multi-query retrieval with smart chunking
- 💾 **Persistent Cache**: Vectors saved on disk - reload in 3 seconds!
- 🚀 **Batch Processing**: 32 chunks per batch for fast vector building
- 🖥️ **Modern GUI**: PyQt6 interface with copy/paste support
- 🇮🇷 **Iranian LLM**: Powered by Sinox API

### 🚀 Installation

```bash
git clone https://github.com/rezaanalytics-byte/Smart-RAG-Engine-ISO-1940-Assistant.git
cd Smart-RAG-Engine-ISO-1940-Assistant

python -m venv venv
venv\Scripts\activate     # Windows
source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### ⚙️ Configuration

Create a `.env` file in the project root:

```env
SINOX_API_KEY=sk-sinox-your-api-key-here
```

Make sure Ollama is running with the embedding model:

```bash
ollama pull nomic-embed-text
```

### 📖 Usage

**GUI Mode (Recommended):**

```bash
python gui.py
```

**CLI Mode:**

```bash
python rag_engine.py
```

### 💡 Example Questions

**English:**

```
What is the balance grade for Pumps?
Calculate U_per for a 25 kg rotor at G 1, running at 6000 rpm
What are the three types of balance errors in ISO 1940-2?
List all machinery that require G 2,5 balance grade
```

**Persian (فارسی):**

```
درجه بالانس توربین‌های گازی چیست؟
تفاوت بین ISO 1940-1 و ISO 1940-2 چیست؟
منابع اصلی خطا در فرآیند بالانس چیست؟
```

### 🏗️ Architecture

```
PDF → pdfplumber → Markdown → Smart Chunking → ChromaDB (Persistent)
                                                              ↓
Answer (Persian/English) ← LLM (Sinox API) ← Multi-Query Retrieval
```

### 📊 Performance

| Operation | Time |
|-----------|------|
| First load (build vectors) | ~2-3 minutes |
| Subsequent loads (from cache) | **~3-5 seconds** |
| Question answering | ~10-20 seconds |

### 📝 License

MIT License - see [LICENSE](LICENSE) file for details.

---

## 🇮🇷 نسخه فارسی

### 📖 معرفی

**موتور هوشمند RAG** یک سیستم پرسش‌وجوی مبتنی بر Retrieval-Augmented Generation است که برای استاندارد **ISO 1940** (الزامات کیفیت بالانس برای روتورهای صلب) طراحی شده است. این سیستم به مهندسان اجازه می‌دهد سوالات فنی پیچیده درباره بالانس روتور را به **فارسی و انگلیسی** بپرسند و پاسخ‌های دقیق و مستند دریافت کنند.

### ✨ ویژگی‌های کلیدی

- 📚 **پشتیبانی از چند سند**: پردازش همزمان چندین PDF (ISO 1940-1 و ISO 1940-2)
- 🌐 **پرسش‌وجوی دو زبانه**: پرسش به فارسی یا انگلیسی
- 📊 **استخراج هوشمند جداول**: استخراج و درک خودکار جداول از PDF
- 🔢 **محاسبات مهندسی**: انجام محاسبات دقیق (U_per، درجه G، Ω)
- 🎯 **بدون توهم**: تشخیص صادقانه NOT_FOUND وقتی اطلاعات موجود نیست
- ⚡ **بازیابی سریع**: Multi-query retrieval با smart chunking
- 💾 **کش پایدار**: ذخیره vectors روی دیسک - بارگذاری مجدد در 3 ثانیه!
- 🚀 **پردازش دسته‌ای**: 32 chunk در هر batch برای ساخت سریع vectors
- 🖥️ **رابط کاربری مدرن**: PyQt6 با پشتیبانی کامل کپی/پیست
- 🇮🇷 **LLM ایرانی**: استفاده از API سینوکس (بدون محدودیت در نسخه پولی)

### 🚀 نصب

```bash
git clone https://github.com/rezaanalytics-byte/Smart-RAG-Engine-ISO-1940-Assistant.git
cd Smart-RAG-Engine-ISO-1940-Assistant

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

### ⚙️ پیکربندی

فایل `.env` در ریشه پروژه بسازید:

```env
SINOX_API_KEY=sk-sinox-کلید-api-شما
```

مدل embedding را دانلود کنید:

```bash
ollama pull nomic-embed-text
```

### 📖 استفاده

**رابط گرافیکی (توصیه می‌شود):**

```bash
python gui.py
```

**خط فرمان:**

```bash
python rag_engine.py
```

### 💡 نمونه سوالات

**فارسی:**

```
درجه بالانس توربین‌های گازی چیست؟
تفاوت ISO 1940-1 و ISO 1940-2 چیست؟
منابع اصلی خطا در بالانس چیست؟
```

**انگلیسی:**

```
What is the balance grade for Pumps?
Calculate U_per for a 25 kg rotor at G 1, 6000 rpm
```

### 📊 عملکرد

| عملیات | زمان |
|--------|------|
| بار اول (ساخت vectors) | ~2-3 دقیقه |
| بارهای بعدی (از cache) | **~3-5 ثانیه** |
| پاسخ به سوال | ~10-20 ثانیه |

### 📝 مجوز

این پروژه تحت مجوز MIT منتشر شده است - جزئیات در فایل [LICENSE](LICENSE).

---

<div align="center">

**Made with ❤️ for engineers | ساخته شده با ❤️ برای مهندسان**

[⭐ Star](https://github.com/rezaanalytics-byte/Smart-RAG-Engine-ISO-1940-Assistant) • 
[🐛 Issues](https://github.com/rezaanalytics-byte/Smart-RAG-Engine-ISO-1940-Assistant/issues)

</div>
