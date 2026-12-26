"""База знаний и RAG-поиск: регламенты диспетчера, выдержки из ПДД, загруженные пользователем файлы и веб-страницы.

Пайплайн: документы -> чанки (RecursiveCharacterTextSplitter) -> эмбеддинги rubert-tiny2 -> FAISS -> поиск top-k.
Пересобрать индекс: python -m assistant.rag --build
"""
import json
import re
import sys
from datetime import date
from pathlib import Path
from time import time

import requests
from bs4 import BeautifulSoup
import numpy as np
import transformers
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from assistant import api_log
from assistant.config import EMBEDDINGS_MODEL, INDEX_DIR, KB_DIR

PDD_URL = "https://base.garant.ru/1305770/"
PDD_FILE = KB_DIR / "10_pdd_razdely_2_7.txt"
transformers.logging.set_verbosity_error()
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100,
                                          separators=["\n## ", "\n\n", "\n", ". ", " "])


def download_pdd():
    """Интернет-данные: разделы 2 и 7 Правил дорожного движения с сайта Гарант (только текст пунктов)."""
    r = requests.get(PDD_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.encoding = r.apparent_encoding
    paragraphs = BeautifulSoup(r.text, "html.parser").find_all("p")
    keep, out = False, []
    for p in paragraphs:
        text = p.get_text(" ", strip=True)
        if p.get("class") == ["s_3"]:  # заголовки разделов
            keep = text.startswith(("2. Общие обязанности водителей", "7. Применение аварийной"))
        if keep and p.get("class") in (["s_1"], ["s_3"]) and text:
            text = re.sub(r"\s+([.,;:)])", r"\1", text)
            text = re.sub(r"\*\(\d+(\.\d+)*\)", "", text)
            out.append(("\n## " if p.get("class") == ["s_3"] else "") + text)
    header = f"# Правила дорожного движения РФ (выдержки: разделы 2 и 7)\nИсточник: {PDD_URL}, загружено {date.today():%d.%m.%Y}\n"
    PDD_FILE.write_text(header + "\n".join(out), encoding="utf-8")
    print(f"ПДД: сохранено {len(out)} абзацев в {PDD_FILE.name}")


def tokenize(text):
    """Токены для BM25: нижний регистр, слова усечены до 6 букв (грубая замена лемматизации:
    «задержка», «задержке», «задержки» -> «задерж»)."""
    return [w[:6] for w in re.findall(r"\w+", text.lower())]


def read_file(path):
    """Текст из .md/.txt/.pdf/.docx."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if ext == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    raise ValueError(f"Неподдерживаемый формат: {ext}")


def to_documents(text, source):
    """Делит документ на фрагменты. Заголовок документа добавляется к каждому: иначе во фрагменте
    «Завершение» не видно, что он из регламента по ДТП, и поиск его не находит."""
    title = text.strip().splitlines()[0].lstrip("# ").strip() if text.strip() else source
    chunks = SPLITTER.split_documents([Document(page_content=text, metadata={"source": source, "title": title})])
    if len(chunks) > 1 and len(chunks[0].page_content) < 250:  # фрагмент из одного заголовка не нужен
        chunks = chunks[1:]
    for i, c in enumerate(chunks):
        c.metadata["chunk"] = i
        if not c.page_content.startswith("# "):
            c.page_content = f"{title}\n{c.page_content}"
    return chunks


class KnowledgeBase:
    def __init__(self):
        self.emb = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL, encode_kwargs={"normalize_embeddings": True})
        manifest = INDEX_DIR / "manifest.json"
        files = sorted(p.name for p in KB_DIR.iterdir() if p.is_file())
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")).get("files") == files:
            self.vs = FAISS.load_local(str(INDEX_DIR), self.emb, allow_dangerous_deserialization=True)
            self.make_retriever()
        else:
            self.build()

    def make_retriever(self, k=4, weights=(0.5, 0.5)):
        """Гибридный поиск: эмбеддинги (смысл) + BM25 (точные слова), объединение EnsembleRetriever.
        Веса подобраны на 30 вопросах из eval_parts.py."""
        docs = list(self.vs.docstore._dict.values())

        def ensemble(k):
            bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenize, k=k)
            dense = self.vs.as_retriever(search_kwargs={"k": k})
            return EnsembleRetriever(retrievers=[dense, bm25], weights=list(weights))
        self.retriever = ensemble(k)
        self.full = ensemble(len(docs))  # все фрагменты по порядку, нужен для поиска внутри одного документа

    def build(self):
        if not PDD_FILE.exists():
            try:
                download_pdd()
            except Exception as e:
                print("Не удалось загрузить ПДД:", e)
        docs = []
        for p in sorted(KB_DIR.iterdir()):
            if p.is_file():
                docs += to_documents(read_file(p), p.name)
        self.vs = FAISS.from_documents(docs, self.emb)
        self.save()
        self.make_retriever()
        print(f"Индекс FAISS: {len(docs)} чанков из {len(list(KB_DIR.iterdir()))} файлов")

    def save(self):
        self.vs.save_local(str(INDEX_DIR))
        files = sorted(p.name for p in KB_DIR.iterdir() if p.is_file())
        (INDEX_DIR / "manifest.json").write_text(json.dumps({"files": files}, ensure_ascii=False), encoding="utf-8")

    def search(self, query, k=4, only=None):
        """Список найденных чанков: текст, источник, место в выдаче и косинусное сходство с вопросом.
        only - начало имени файла: искать только в этом документе (фильтр по метаданным)."""
        t0 = time()
        docs = self.full.invoke(query) if only else self.retriever.invoke(query)
        docs = ([d for d in docs if d.metadata["source"].startswith(only)] if only else docs)[:k]
        q = np.array(self.emb.embed_query(query))
        sims = np.array(self.emb.embed_documents([d.page_content for d in docs])) @ q if docs else []
        found = [{"rank": i + 1, "text": d.page_content, "source": d.metadata.get("source"),
                  "title": d.metadata.get("title"), "score": round(float(s), 3)} for i, (d, s) in enumerate(zip(docs, sims))]
        api_log.add_model("Эмбеддинги и поиск", f"{EMBEDDINGS_MODEL} + FAISS + BM25", t0, {"query": query, "k": k, "документ": only or "все"},
                          {"вектор запроса": q.round(4).tolist(), "найдено": found})
        return found

    def add_documents(self, docs, source):
        """Добавляет документ в индекс. Если такой уже был, старые фрагменты удаляются."""
        old = [i for i, d in self.vs.docstore._dict.items() if d.metadata["source"] == source]
        if old:
            self.vs.delete(old)
        self.vs.add_documents(docs)
        self.save()
        self.make_retriever()
        return len(docs)

    def add_file(self, path):
        """Текстовые файлы пользователя: файл копируется в базу знаний и добавляется в индекс."""
        path = Path(path)
        target = KB_DIR / path.name
        if path.resolve() != target.resolve():
            target.write_bytes(path.read_bytes())
        return self.add_documents(to_documents(read_file(target), target.name), target.name)

    def add_url(self, url):
        """Интернет-данные: текст веб-страницы добавляется в индекс."""
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.encoding = r.apparent_encoding
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = "\n".join(("\n## " if p.name.startswith("h") else "") + p.get_text(" ", strip=True)  # заголовки -> Markdown
                         for p in soup.find_all(["h1", "h2", "h3", "p", "li"]))
        title = soup.title.get_text(strip=True) if soup.title else url
        name = re.sub(r"[^\w]+", "_", url.split("//")[-1])[:60] + ".txt"
        (KB_DIR / name).write_text(f"# {title}\nИсточник: {url}\n\n{text}", encoding="utf-8")
        return self.add_documents(to_documents((KB_DIR / name).read_text(encoding="utf-8"), name), name)

    def list_documents(self):
        return sorted(p.name for p in KB_DIR.iterdir() if p.is_file())


if __name__ == "__main__":
    if "--build" in sys.argv:
        if "--pdd" in sys.argv:
            download_pdd()
        KnowledgeBase().build()
    kb = KnowledgeBase()
    for q in ["что делать при отказе светофора", "когда выпускать резервный автобус при задержке",
              "обязанности водителя при ДТП", "на каком расстоянии выставить знак аварийной остановки"]:
        print("\nВопрос:", q)
        for r in kb.search(q, 3):
            print(f"  {r['rank']}. {r['score']:.3f} {r['source']}: {r['text'][:90]!r}")
