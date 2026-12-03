import os
import re
import time
import glob
import pdfplumber
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

os.environ["OLLAMA_HOST"] = "http://localhost:11434"

class SmartRAGEngine:
    """
    Version 14.0 - Multi-Document Sinox Smart Edition
    
    New features:
    ✅ Multi-PDF support (folder or single file)
    ✅ Source tracking (which PDF + page)
    ✅ All v13.5 improvements preserved
    """

    def __init__(
        self,
        llm_model="t-deepseek-v4-flash",
        query_model="t-deepseek-v4-flash",
        embed_model="nomic-embed-text",
    ):
        self.ollama_url = "http://localhost:11434"
        self.sinox_base = "https://sinoxapi.com/v1"
        self.sinox_key = os.getenv("SINOX_API_KEY")
        if not self.sinox_key:
            raise ValueError("SINOX_API_KEY not found in .env file!")

        self.llm_model = llm_model
        self.query_model = query_model
        self.embed_model = embed_model
        
        # Auto-detect tier based on model name
        self.is_free_tier = llm_model.startswith("free-") or llm_model == "sinox"
        self.rate_limit_delay = 6 if self.is_free_tier else 0
        
        self.vectorstore = None
        self.retriever = None
        self.rag_chain = None
        self.answer_translator = None
        self.query_generator = None
        self.chunks_debug = []
        self.pdf_sources = []  # Track loaded PDFs

    # ==================== Table Extraction ====================

    def _rows_to_markdown(self, rows):
        """Convert table rows to Markdown format"""
        if not rows:
            return ""

        rows = [r for r in rows if not (r[0] and str(r[0]).strip().startswith("NOTE"))]

        seen, unique = set(), []
        for r in rows:
            t = tuple(str(c).strip() if c else "" for c in r)
            if t not in seen:
                seen.add(t)
                unique.append(r)

        if not unique:
            return ""

        md = []
        for i, r in enumerate(unique):
            cells = []
            for c in r:
                if not c:
                    cells.append("")
                    continue
                txt = str(c).strip().replace("|", "\\|").replace("\n", " ")
                txt = re.sub(r"([a-z])([A-Z])", r"\1 \2", txt)
                txt = re.sub(r"([,\(])([A-Za-z])", r"\1 \2", txt)
                cells.append(txt)
            md.append("| " + " | ".join(cells) + " |")
            if i == 0:
                md.append("|" + "|".join(["---"] * len(cells)) + "|")

        return "\n".join(md)

    def _extract_page_content(self, page):
        """Extract structured content from a PDF page"""
        parts, all_rows = [], []
        try:
            for t in page.find_tables():
                rows = t.extract()
                if rows:
                    all_rows.extend(rows)
        except Exception:
            pass

        if all_rows:
            md = self._rows_to_markdown(all_rows)
            if md:
                parts.append("## TABLE\n" + md)

        text = page.extract_text()
        if text:
            parts.append("## TEXT\n" + text)

        return "\n\n".join(parts)

    def _pdf_to_markdown(self, file_path, progress_callback=None):
        """Convert a single PDF to Markdown"""
        out = []
        file_name = os.path.basename(file_path)
        with pdfplumber.open(file_path) as pdf:
            total = len(pdf.pages)
            for n, page in enumerate(pdf.pages):
                content = self._extract_page_content(page)
                if content.strip():
                    out.append(
                        Document(
                            page_content=content,
                            metadata={
                                "page": n,
                                "source": file_name,
                                "full_path": file_path,
                            },
                        )
                    )
                if progress_callback and (n % 5 == 0 or n == total - 1):
                    progress_callback(f"📄 {file_name}: Page {n + 1}/{total}")
        return out

    def _smart_chunk(self, page_documents, progress_callback=None):
        """Smart chunking for documents"""
        final, MAX_CHUNK = [], 3000
        for doc in page_documents:
            content = doc.page_content
            if len(content) <= MAX_CHUNK:
                final.append(doc)
                continue
            for sec in re.split(r"(?=## (?:TABLE|TEXT))", content):
                sec = sec.strip()
                if not sec:
                    continue
                if sec.startswith("## TABLE"):
                    final.append(Document(page_content=sec, metadata=doc.metadata))
                elif len(sec) > MAX_CHUNK:
                    cur = ""
                    for para in sec.split("\n\n"):
                        if len(cur) + len(para) > MAX_CHUNK and cur:
                            final.append(
                                Document(page_content=cur.strip(), metadata=doc.metadata)
                            )
                            cur = para
                        else:
                            cur += "\n\n" + para
                    if cur.strip():
                        final.append(
                            Document(page_content=cur.strip(), metadata=doc.metadata)
                        )
                else:
                    final.append(Document(page_content=sec, metadata=doc.metadata))
        if progress_callback:
            progress_callback(f"✂️ {len(final)} smart chunks created")
        return final

    def _collect_pdf_paths(self, path):
        """Collect PDF paths from file or folder"""
        path = path.strip().strip('"')
        if os.path.isfile(path) and path.lower().endswith('.pdf'):
            return [path]
        elif os.path.isdir(path):
            pdfs = sorted(glob.glob(os.path.join(path, "*.pdf")))
            return pdfs
        else:
            return []

    def load_and_build(self, path, progress_callback=None):
        """Load PDF(s) from file or folder and build vector store"""
        pdf_paths = self._collect_pdf_paths(path)
        if not pdf_paths:
            raise ValueError(f"No PDF files found at: {path}")
        
        self.pdf_sources = pdf_paths
        
        if progress_callback:
            progress_callback(f"📂 Found {len(pdf_paths)} PDF file(s)")
        
        # Process all PDFs
        all_page_docs = []
        for pdf_path in pdf_paths:
            if progress_callback:
                progress_callback(f"📂 Processing: {os.path.basename(pdf_path)}")
            page_docs = self._pdf_to_markdown(pdf_path, progress_callback)
            all_page_docs.extend(page_docs)
        
        if progress_callback:
            progress_callback(f"✅ {len(all_page_docs)} total pages processed from {len(pdf_paths)} PDF(s)")
        
        if progress_callback:
            progress_callback("✂️ Smart chunking...")
        chunks = self._smart_chunk(all_page_docs, progress_callback)
        self.chunks_debug = chunks
        
        if progress_callback:
            progress_callback("🔢 Building vectors...")
        embeddings = OllamaEmbeddings(model=self.embed_model, base_url=self.ollama_url)
        self.vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 8})
        self._build_chains()
        
        if progress_callback:
            progress_callback("🎉 System ready for questions!")
        return True

    def _build_chains(self):
        """Build LLM chains with Sinox API"""
        query_llm = ChatOpenAI(
            model=self.query_model,
            openai_api_key=self.sinox_key,
            openai_api_base=self.sinox_base,
            temperature=0.5,
            max_tokens=200,
            timeout=30,
            max_retries=2,
        )
        answer_llm = ChatOpenAI(
            model=self.llm_model,
            openai_api_key=self.sinox_key,
            openai_api_base=self.sinox_base,
            temperature=0.1,
            max_tokens=1000,  # Increased for multi-doc answers
            timeout=40,
            max_retries=2,
        )

        query_gen_prompt = ChatPromptTemplate.from_template(
            """You are a search query generator for ISO 1940 (mechanical balancing standard, Parts 1 and 2).
Generate exactly 3 short English search queries (max 10 words each).
NO explanations, NO meta-text, ONLY the queries.

Persian-to-English glossary:
- فن = Fans (NOT art)
- پمپ = Pumps
- توربین = Turbines
- کمپرسور = Compressors
- چرخ‌دنده = Gears
- ژیروسکوپ = Gyroscopes
- روتور = Rotor
- بالانس = Balance/Balancing

Question: {question}

Queries (one per line, English only):"""
        )
        self.query_generator = (
            {"question": RunnablePassthrough()}
            | query_gen_prompt
            | query_llm
            | StrOutputParser()
        )

        # Enhanced prompt mentioning both parts
        rag_prompt = ChatPromptTemplate.from_template(
            """You are an expert mechanical engineer specializing in ISO 1940 (Parts 1 and 2).
Answer using ONLY the provided context. If context lacks info, say NOT_FOUND.

Context:
{context}

Question: {question}

CRITICAL RULES:
1. In ISO 1940, a SMALLER G number means HIGHER precision (tighter tolerance).
   G 0.4 = most precise, G 4000 = least precise. Never reverse this.
2. If asked for a specific grade, return the exact value (e.g. "G 6,3").
3. If asked to LIST machinery, give the COMPLETE list from the table.
4. If asked to COMPARE, explain both grades and which is more precise.
5. If asked to CALCULATE, apply the formula with given numbers.
6. Glossary: 'فن' = Fans, 'پمپ' = Pumps, 'توربین' = Turbines, 'کمپرسور' = Compressors.
7. Mention which part (ISO 1940-1 or ISO 1940-2) the info comes from when relevant.

EXAMPLES:
Q: "Calculate U_per for 10 kg rotor at G 2.5, 3000 rpm"
A: "Ω ≈ n/10 = 300 rad/s. U_per = 1000 × (2.5 × 10) / 300 = 83.3 g·mm"

Q: "Is G 1 better than G 6.3 for pumps?"
A: "Yes! ISO 1940-1 Table 1 specifies G 6.3 for Pumps. G 1 is more precise (smaller number), so it exceeds the ISO requirement."

Q: "What is the balance grade for Pumps?"
A: "G 6,3 (per ISO 1940-1 Table 1)"

Answer:"""
        )
        self.rag_chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | rag_prompt
            | answer_llm
            | StrOutputParser()
        )

        translate_prompt = ChatPromptTemplate.from_template(
            """Translate the following text to Persian (Farsi). 
ONLY translate what is given. Do NOT add any extra information.
Keep technical terms UNCHANGED: G 6,3, G 2,5, Pumps, Compressors, Fans, Gears, Turbines, mm/s, ISO 1940, U_per, e_per, Ω.

Text: {text}

Persian Translation:"""
        )
        self.answer_translator = (
            {"text": RunnablePassthrough()}
            | translate_prompt
            | answer_llm
            | StrOutputParser()
        )

    def _is_persian(self, text):
        return bool(re.search(r"[آ-ی]", text))

    def _is_gibberish(self, text):
        if not text or len(text) > 2000:
            return True
        normal = sum(1 for c in text if c.isalnum() or c in ' .,;:!?()[]{}-\'"')
        return (normal / max(len(text), 1)) < 0.5

    def _check_not_found(self, answer):
        if not answer:
            return True
        answer_stripped = answer.strip()
        if answer_stripped.upper().startswith("NOT_FOUND"):
            after_marker = answer_stripped[len("NOT_FOUND"):].strip()
            if len(after_marker) > 100:
                return False
            return True
        if 'NOT_FOUND' in answer_stripped.upper() and len(answer_stripped) > 300:
            return False
        return 'NOT_FOUND' in answer_stripped.upper()

    def _translate_persian_to_english(self, question):
        try:
            translate_prompt = ChatPromptTemplate.from_template(
                """Translate this Persian question to English. ONLY the translation, nothing else.
                
Question: {question}

English:"""
            )
            translate_chain = (
                {"question": RunnablePassthrough()}
                | translate_prompt
                | ChatOpenAI(
                    model=self.query_model,
                    openai_api_key=self.sinox_key,
                    openai_api_base=self.sinox_base,
                    temperature=0.3,
                    max_tokens=100,
                    timeout=20,
                    max_retries=1,
                )
                | StrOutputParser()
            )
            return translate_chain.invoke(question).strip()
        except Exception as e:
            print(f"⚠️ Translation failed ({str(e)[:60]}), using original question")
            return question

    def _generate_sub_queries(self, question):
        try:
            if self._is_persian(question):
                question_en = self._translate_persian_to_english(question)
                print(f"🔄 Translated to English: {question_en}")
            else:
                question_en = question
            
            res = self.query_generator.invoke(question_en)
            queries = []
            for line in res.split("\n"):
                line = re.sub(r"^\d+[\.\)]\s*", "", line.strip()).strip('"\'')
                if line and len(line) > 5 and len(line) < 100:
                    if not any(word in line.lower() for word in 
                               ['we need', 'generate', 'query', 'possible', 'craft', 'focus']):
                        queries.append(line)
            
            if not queries:
                queries = [question_en]
            
            return queries[:3]
        except Exception as e:
            print(f"⚠️ Sub-query generation failed ({str(e)[:60]}), using original question")
            return [question]

    def _multi_query_retrieve(self, question, progress_callback=None):
        sub_queries = self._generate_sub_queries(question)
        if progress_callback:
            progress_callback(f"🔍 Sub-queries: {sub_queries}")
        all_docs, seen = [], set()
        for q in sub_queries:
            for doc in self.retriever.invoke(q):
                if doc.page_content not in seen:
                    seen.add(doc.page_content)
                    all_docs.append(doc)
            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)
        if progress_callback:
            progress_callback(f"✅ {len(all_docs)} unique chunks found")
        return all_docs

    def ask(self, question, progress_callback=None, max_retries=3):
        is_persian = self._is_persian(question)
        if progress_callback:
            progress_callback("🔍 Searching...")

        docs = self._multi_query_retrieve(question, progress_callback)

        # Build context with source info
        context_parts, total, MAX_CONTEXT = [], 0, 4000
        table_docs = [d for d in docs if "## TABLE" in d.page_content]
        text_docs = [d for d in docs if "## TABLE" not in d.page_content]

        for doc in table_docs:
            if total + len(doc.page_content) > MAX_CONTEXT:
                rem = MAX_CONTEXT - total
                if rem > 300:
                    context_parts.append(doc.page_content[:rem])
                    total += rem
                break
            context_parts.append(doc.page_content)
            total += len(doc.page_content)

        for doc in text_docs:
            if total + len(doc.page_content) > MAX_CONTEXT:
                rem = MAX_CONTEXT - total
                if rem > 200:
                    context_parts.append(doc.page_content[:rem])
                    total += rem
                break
            context_parts.append(doc.page_content)
            total += len(doc.page_content)

        context_text = "\n\n".join(context_parts)
        if progress_callback:
            progress_callback(f"✅ Context: {len(context_text)} chars")

        answer_en = None
        for attempt in range(max_retries + 1):
            try:
                if progress_callback and attempt > 0:
                    progress_callback(f"🔄 Attempt {attempt + 1}...")
                answer_en = self.rag_chain.invoke(
                    {"context": context_text, "question": question}
                )
                break
            except Exception as e:
                if attempt == max_retries:
                    if progress_callback:
                        progress_callback(f"❌ Error: {str(e)[:100]}")
                    return "❌ Error generating answer."
                if self.rate_limit_delay > 0:
                    time.sleep(self.rate_limit_delay)

        if progress_callback:
            progress_callback(f"🔍 Raw output:\n{answer_en[:300]}")

        if not answer_en or len(answer_en.strip()) < 2:
            return "❌ Model did not produce a valid answer."
        
        if self._check_not_found(answer_en):
            return "❌ This information is not in the document."
            
        if self._is_gibberish(answer_en):
            return "⚠️ Model produced unclear output."

        # Translate if Persian
        if is_persian:
            if len(answer_en.strip()) < 50:
                if self.rate_limit_delay > 0:
                    time.sleep(self.rate_limit_delay)
                return answer_en
            try:
                translated = self.answer_translator.invoke(answer_en)
                result = answer_en if self._is_gibberish(translated) else translated
                if self.rate_limit_delay > 0:
                    time.sleep(self.rate_limit_delay)
                return result
            except Exception:
                if self.rate_limit_delay > 0:
                    time.sleep(self.rate_limit_delay)
                return answer_en

        if self.rate_limit_delay > 0:
            time.sleep(self.rate_limit_delay)
        return answer_en

    def get_debug_info(self, question):
        return self.retriever.invoke(question)


def main():
    print("\n" + "=" * 60)
    print("🧠 Smart RAG Engine v14.0 - Multi-Document Edition")
    print("=" * 60)

    path = input("\nPDF path (file or folder): ").strip().strip('"')
    if not os.path.exists(path):
        print("❌ Path not found!")
        return

    engine = SmartRAGEngine()

    if engine.is_free_tier:
        print(f"\n⚠️ Free tier mode: {engine.rate_limit_delay} sec wait between requests")
    else:
        print(f"\n✅ Paid tier mode: No rate limit (unlimited speed)")
        print(f"   Model: {engine.llm_model}")
    print(f"   Retrieval k: 8")
    print(f"   Persian auto-translation: Enabled")
    print(f"   Multi-document support: Enabled")

    def progress(msg):
        print(msg)

    engine.load_and_build(path, progress)
    
    print(f"\n📚 Loaded PDFs:")
    for src in engine.pdf_sources:
        print(f"   • {os.path.basename(src)}")
    print("\n🎉 Ready! (exit to quit)")

    while True:
        try:
            question = input("\n❓ Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break
        if question.lower() == "exit":
            print("\n👋 Goodbye!")
            break
        if not question:
            continue
        answer = engine.ask(question, progress)
        print(f"\n💡 Answer:\n{answer}")


if __name__ == "__main__":
    main()