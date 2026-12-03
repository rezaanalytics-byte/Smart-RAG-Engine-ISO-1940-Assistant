<div align="center">

# 🧠 Smart RAG Engine - ISO 1940 Assistant

### 🇬🇧 AI-Powered Question Answering for Mechanical Balancing Standards

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-orange.svg)](https://langchain.com)

</div>

---

## 🇬🇧 English Version

### 📖 Overview

**Smart RAG Engine** is an intelligent Retrieval-Augmented Generation (RAG) system designed for querying **ISO 1940** mechanical balancing standards. It enables engineers to ask complex technical questions about rotor balancing in both **English and Persian**, receiving precise, context-aware answers backed by official standards.

### ✨ Key Features

- 📚 **Multi-Document Support**: Process multiple PDFs simultaneously (ISO 1940-1 & 1940-2)
- 🌐 **Bilingual Queries**: Ask questions in English or Persian (Farsi)
- 📊 **Smart Table Extraction**: Automatically extracts and understands tables from PDFs
- 🔢 **Engineering Calculations**: Performs precise calculations (U_per, G grade, Ω)
- 🎯 **No Hallucination**: Honest NOT_FOUND detection when information is unavailable
- ⚡ **Fast Retrieval**: Multi-query retrieval with smart chunking
- 🇮🇷 **Iranian LLM**: Powered by Sinox API (no rate limits on paid tier)

### 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/rezaanalytics-byte/Smart-RAG-Engine-ISO-1940-Assistant.git
cd Smart-RAG-Engine-ISO-1940-Assistant


# 🧠 Smart RAG Engine - ISO 1940 Assistant

موتور هوشمند پرسش‌وجو بر اساس استاندارد ISO 1940 (بالانس مکانیکی روتورها)

## ✨ ویژگی‌ها

- ✅ پشتیبانی از چندین PDF (ISO 1940-1 و ISO 1940-2)
- ✅ پرسش به فارسی و انگلیسی
- ✅ ترجمه خودکار سوالات فارسی به انگلیسی
- ✅ استخراج هوشمند جداول از PDF
- ✅ محاسبات مهندسی دقیق (U_per, G grade, etc.)
- ✅ تشخیص هوشمند NOT_FOUND (جلوگیری از توهم)
- ✅ استفاده از API ایرانی Sinox (بدون Rate Limit در نسخه پولی)

## 🚀 نصب

```bash
pip install -r requirements.txt

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
