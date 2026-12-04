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
import chromadb
from chromadb.config import Settings

os.environ["OLLAMA_HOST"] = "http://localhost:11434"
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"

load_dotenv()


class RAGEngine:
    """
    Version 14.2 - Batch Processing + Persistent Cache
    ✅ Batch vector building (32 chunks per batch)
    ✅ Persistent ChromaDB storage
    ✅ Fast reload from cache
    ✅ Reduced NOT_FOUND false positives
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
        
        self.is_free_tier = llm_model.startswith("free-") or llm_model == "sinox"
        self.rate_limit_delay = 2 if self.is_free_tier else 0
        
        self.vectorstore = None
        self.retriever = None
        self.rag_chain = None
        self.answer_translator = None
        self.query_generator = None
        self.chunks_debug = []
        self.pdf_sources = []
        self._answer_cache = {}
        
        # ✅ مسیر persistent storage
        self.persist_directory = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "chroma_db"
        )

    def _rows_to_markdown(self, rows):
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
                            metadata={"page": n, "source": file_name, "full_path": file_path},
                        )
                    )
                if progress_callback and (n % 5 == 0 or n == total - 1):
                    progress_callback(f"📄 {file_name}: Page {n + 1}/{total}")
        return out

    def _smart_chunk(self, page_documents, progress_callback=None):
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
                            final.append(Document(page_content=cur.strip(), metadata=doc.metadata))
                            cur = para
                        else:
                            cur += "\n\n" + para
                    if cur.strip():
                        final.append(Document(page_content=cur.strip(), metadata=doc.metadata))
                else:
                    final.append(Document(page_content=sec, metadata=doc.metadata))
        if progress_callback:
            progress_callback(f"✂️ {len(final)} smart chunks created")
        return final

    def _collect_pdf_paths(self, path):
        path = path.strip().strip('"')
        if os.path.isfile(path) and path.lower().endswith('.pdf'):
            return [path]
        elif os.path.isdir(path):
            return sorted(glob.glob(os.path.join(path, "*.pdf")))
        return []

    def _has_valid_cache(self, pdf_paths):
        """بررسی وجود cache معتبر"""
        cache_info_file = os.path.join(self.persist_directory, "cache_info.txt")
        if not os.path.exists(cache_info_file):
            return False
        try:
            with open(cache_info_file, "r", encoding="utf-8") as f:
                cached_paths = [line.strip() for line in f.readlines() if line.strip()]
            return sorted(cached_paths) == sorted([os.path.abspath(p) for p in pdf_paths])
        except:
            return False

    def _save_cache_info(self, pdf_paths):
        """ذخیره اطلاعات cache"""
        os.makedirs(self.persist_directory, exist_ok=True)
        cache_info_file = os.path.join(self.persist_directory, "cache_info.txt")
        with open(cache_info_file, "w", encoding="utf-8") as f:
            for p in pdf_paths:
                f.write(os.path.abspath(p) + "\n")

    def _load_from_cache(self, progress_callback=None):
        """بارگذاری سریع از cache"""
        if progress_callback:
            progress_callback("⚡ Loading from cache...")
        
        embeddings = OllamaEmbeddings(
            model=self.embed_model,
            base_url=self.ollama_url
        )
        
        chroma_client = chromadb.PersistentClient(path=self.persist_directory)
        
        self.vectorstore = Chroma(
            client=chroma_client,
            collection_name="rag_collection",
            embedding_function=embeddings
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 8})
        self._build_chains()
        
        if progress_callback:
            progress_callback("✅ Cache loaded successfully!")
        return True

    def _build_vectors_batch(self, chunks, progress_callback=None):
        """ساخت vectors به صورت batch"""
        if progress_callback:
            progress_callback("🔢 Building vectors (batch mode)...")
        
        import shutil
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)
        
        os.makedirs(self.persist_directory, exist_ok=True)
        
        chroma_client = chromadb.PersistentClient(path=self.persist_directory)
        
        try:
            chroma_client.delete_collection("rag_collection")
        except:
            pass
        
        collection = chroma_client.create_collection(
            name="rag_collection",
            metadata={"hnsw:space": "cosine"}
        )
        
        embeddings = OllamaEmbeddings(
            model=self.embed_model,
            base_url=self.ollama_url
        )
        
        batch_size = 32
        total_chunks = len(chunks)
        
        for i in range(0, total_chunks, batch_size):
            batch = chunks[i:i+batch_size]
            batch_texts = [doc.page_content for doc in batch]
            batch_ids = [f"chunk_{i+j}" for j in range(len(batch))]
            batch_metadatas = [doc.metadata for doc in batch]
            
            batch_embeddings = embeddings.embed_documents(batch_texts)
            
            collection.add(
                documents=batch_texts,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
            
            if progress_callback:
                progress_callback(f"🔢 Vectors: {min(i+batch_size, total_chunks)}/{total_chunks}")
        
        self.vectorstore = Chroma(
            client=chroma_client,
            collection_name="rag_collection",
            embedding_function=embeddings
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 8})
        self._build_chains()

    def load_and_build(self, path, progress_callback=None):
        pdf_paths = self._collect_pdf_paths(path)
        if not pdf_paths:
            raise ValueError(f"No PDF files found at: {path}")
        
        self.pdf_sources = pdf_paths
        
        # ✅ بررسی cache معتبر
        if self._has_valid_cache(pdf_paths):
            return self._load_from_cache(progress_callback)
        
        if progress_callback:
            progress_callback(f"📂 Found {len(pdf_paths)} PDF file(s)")
        
        all_page_docs = []
        for pdf_path in pdf_paths:
            if progress_callback:
                progress_callback(f"📂 Processing: {os.path.basename(pdf_path)}")
            page_docs = self._pdf_to_markdown(pdf_path, progress_callback)
            all_page_docs.extend(page_docs)
        
        if progress_callback:
            progress_callback(f"✅ {len(all_page_docs)} total pages processed")
        if progress_callback:
            progress_callback("✂️ Smart chunking...")
        chunks = self._smart_chunk(all_page_docs, progress_callback)
        self.chunks_debug = chunks
        
        # ✅ ساخت vectors با batch processing
        self._build_vectors_batch(chunks, progress_callback)
        
        # ✅ ذخیره اطلاعات cache
        self._save_cache_info(pdf_paths)
        
        if progress_callback:
            progress_callback("🎉 System ready for questions!")
        return True

    def _build_chains(self):
        query_llm = ChatOpenAI(
            model=self.query_model,
            openai_api_key=self.sinox_key,
            openai_api_base=self.sinox_base,
            temperature=0.5,
            max_tokens=150,
            timeout=20,
            max_retries=1,
        )
        answer_llm = ChatOpenAI(
            model=self.llm_model,
            openai_api_key=self.sinox_key,
            openai_api_base=self.sinox_base,
            temperature=0.1,
            max_tokens=800,
            timeout=30,
            max_retries=1,
        )

        query_gen_prompt = ChatPromptTemplate.from_template(
            """You are a search query generator for ISO 1940 (mechanical balancing standard).
Generate exactly 2 short English search queries (max 8 words each). NO explanations.

Persian-to-English glossary: فن=Fans, پمپ=Pumps, توربین=Turbines, کمپرسور=Compressors, روتور=Rotor, بالانس=Balance.

Question: {question}
Queries (one per line, English only):"""
        )
        self.query_generator = {"question": RunnablePassthrough()} | query_gen_prompt | query_llm | StrOutputParser()

        rag_prompt = ChatPromptTemplate.from_template(
            """You are an expert mechanical engineer specializing in ISO 1940 (Parts 1 and 2).
Answer using ONLY the provided context. If context lacks info, say NOT_FOUND.

Context:
{context}

Question: {question}

CRITICAL RULES:
1. SMALLER G number = HIGHER precision (G 0.4 > G 4000).
2. Return exact values (e.g. "G 6,3").
3. If asked to LIST, give COMPLETE list.
4. If asked to CALCULATE, apply formula with given numbers.
5. Mention which part (ISO 1940-1 or 2) the info comes from.

EXAMPLES:
Q: "Calculate U_per for 10 kg rotor at G 2.5, 3000 rpm"
A: "Ω ≈ 300 rad/s. U_per = 1000 × (2.5 × 10) / 300 = 83.3 g·mm"

Q: "Is G 1 better than G 6.3 for pumps?"
A: "Yes! ISO 1940-1 Table 1 specifies G 6.3 for Pumps. G 1 is more precise."

Answer:"""
        )
        self.rag_chain = {"context": RunnablePassthrough(), "question": RunnablePassthrough()} | rag_prompt | answer_llm | StrOutputParser()

        translate_prompt = ChatPromptTemplate.from_template(
            """Translate to Persian (Farsi). ONLY translate what is given. Keep technical terms UNCHANGED: G 6,3, Pumps, mm/s, ISO 1940, U_per.
Text: {text}
Persian Translation:"""
        )
        self.answer_translator = {"text": RunnablePassthrough()} | translate_prompt | answer_llm | StrOutputParser()

    def _is_persian(self, text):
        return bool(re.search(r"[آ-ی]", text))

    def _is_gibberish(self, text):
        if not text or len(text) > 2000: return True
        normal = sum(1 for c in text if c.isalnum() or c in ' .,;:!?()[]{}-\'"')
        return (normal / max(len(text), 1)) < 0.5

    def _check_not_found(self, answer):
        """تشخیص هوشمند NOT_FOUND - کمتر سخت‌گیرانه"""
        if not answer:
            return True
        s = answer.strip()
        if s.upper() == "NOT_FOUND":
            return True
        if s.upper().startswith("NOT_FOUND"):
            after = s[len("NOT_FOUND"):].strip()
            if len(after) < 50:
                return True
            return False
        if 'NOT_FOUND' in s.upper() and len(s) > 300:
            return False
        if 'NOT_FOUND' in s.upper() and len(s) < 150:
            return True
        return False

    def _translate_persian_to_english(self, question):
        try:
            prompt = ChatPromptTemplate.from_template(
                """Translate this Persian question to English. ONLY the translation.
Question: {question}
English:"""
            )
            chain = {"question": RunnablePassthrough()} | prompt | ChatOpenAI(
                model=self.query_model,
                openai_api_key=self.sinox_key,
                openai_api_base=self.sinox_base,
                temperature=0.3,
                max_tokens=50,
                timeout=15,
                max_retries=1,
            ) | StrOutputParser()
            return chain.invoke(question).strip()
        except:
            return question

    def _generate_sub_queries(self, question):
        try:
            q_en = self._translate_persian_to_english(question) if self._is_persian(question) else question
            if self._is_persian(question):
                print(f"🔄 Translated: {q_en}")
            res = self.query_generator.invoke(q_en)
            queries = []
            for line in res.split("\n"):
                line = re.sub(r"^\d+[\.\)]\s*", "", line.strip()).strip('"\'')
                if 5 < len(line) < 100 and not any(w in line.lower() for w in ['we need', 'generate', 'query']):
                    queries.append(line)
            return queries[:2] if queries else [q_en]
        except:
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

    def ask(self, question, progress_callback=None, max_retries=2):
        start_time = time.time()
        cache_key = question.strip().lower()
        if cache_key in self._answer_cache:
            if progress_callback:
                progress_callback("⚡ پاسخ از cache")
            return self._answer_cache[cache_key]
        
        is_persian = self._is_persian(question)
        if progress_callback:
            progress_callback("🔍 Searching...")
        
        docs = self._multi_query_retrieve(question, progress_callback)

        context_parts, total, MAX_CONTEXT = [], 0, 4000
        table_docs = [d for d in docs if "## TABLE" in d.page_content]
        text_docs = [d for d in docs if "## TABLE" not in d.page_content]
        for doc in table_docs + text_docs:
            if total + len(doc.page_content) > MAX_CONTEXT:
                rem = MAX_CONTEXT - total
                if rem > 200:
                    context_parts.append(doc.page_content[:rem])
                break
            context_parts.append(doc.page_content)
            total += len(doc.page_content)
        context_text = "\n\n".join(context_parts)
        if progress_callback:
            progress_callback(f"✅ Context: {len(context_text)} chars")

        answer_en = None
        for attempt in range(max_retries + 1):
            try:
                answer_en = self.rag_chain.invoke({"context": context_text, "question": question})
                break
            except Exception as e:
                if attempt == max_retries:
                    return f"❌ Error: {str(e)[:100]}"
                if self.rate_limit_delay > 0:
                    time.sleep(self.rate_limit_delay)

        if not answer_en or len(answer_en.strip()) < 2:
            return "❌ Model did not produce a valid answer."
        if self._check_not_found(answer_en):
            return "❌ این اطلاعات در سند یافت نشد."
        if self._is_gibberish(answer_en):
            return "⚠️ Model produced unclear output."

        if is_persian:
            if len(answer_en.strip()) < 50:
                result = answer_en
            else:
                try:
                    translated = self.answer_translator.invoke(answer_en)
                    result = answer_en if self._is_gibberish(translated) else translated
                except:
                    result = answer_en
        else:
            result = answer_en

        self._answer_cache[cache_key] = result
        elapsed = time.time() - start_time
        if progress_callback:
            progress_callback(f"⏱️ زمان پاسخ: {elapsed:.1f} ثانیه")
        return result

    def get_debug_info(self, question):
        return self.retriever.invoke(question)


def main():
    print("\n" + "=" * 60)
    print("🧠 Smart RAG Engine v14.2 - Batch + Persistent Cache")
    print("=" * 60)

    path = input("\nPDF path (file or folder): ").strip().strip('"')
    if not os.path.exists(path):
        print("❌ Path not found!")
        return

    engine = RAGEngine()
    if engine.is_free_tier:
        print(f"\n⚠️ Free tier: {engine.rate_limit_delay} sec wait")
    else:
        print(f"\n✅ Paid tier: No rate limit ({engine.llm_model})")

    def progress(msg): print(msg)

    engine.load_and_build(path, progress)
    print(f"\n📚 Loaded: {', '.join(os.path.basename(p) for p in engine.pdf_sources)}")
    print("🎉 Ready! (type 'exit' to quit)\n")

    while True:
        try:
            question = input("❓ Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break
        if question.lower() == 'exit':
            print("\n👋 Goodbye!")
            break
        if not question:
            continue
        answer = engine.ask(question, progress)
        print(f"\n💡 Answer:\n{answer}\n")


if __name__ == "__main__":
    main()