# -*- coding: utf-8 -*-
# تطبيق RAG بسيط: بيجاوب على أسئلة من مستندات المتجر
# الفكرة: بنحوّل المستندات لـ embeddings ونخزنها في FAISS،
# ولما حد يسأل بنجيب أقرب فقرات ونبعتها للموديل مع السؤال.

import os
import glob

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()  # بيقرا OPENAI_API_KEY من البيئة

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 400      # حجم القطعة بالأحرف
CHUNK_OVERLAP = 80    # التداخل بين القطع عشان منضيعش سياق على الحدود
TOP_K = 3             # عدد الفقرات اللي بنرجعها مع كل سؤال


def load_documents(folder="data"):
    """بيقرا كل ملفات التكست في فولدر data ويرجع (اسم الملف، النص)."""
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read().strip()))
    return docs


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """بيقطّع النص لقطع متداخلة، بيحاول يفصل على حدود الفقرات."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            cut = text.rfind("\n", start, end)  # نفضل نقطع على سطر جديد
            if cut > start:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end - overlap > start else end
    return chunks


def embed_texts(texts):
    """بيحوّل قايمة نصوص لـ vectors مطبّعة (normalized) عشان التشابه يبقى cosine."""
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype="float32")
    faiss.normalize_L2(vecs)
    return vecs


def build_index(chunks):
    """بيبني فهرس FAISS من الـ embeddings. IndexFlatIP بحث دقيق بضرب داخلي."""
    vecs = embed_texts([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def retrieve(index, chunks, question, k=TOP_K):
    """بيرجع أقرب k فقرات للسؤال مع درجة التشابه."""
    q = embed_texts([question])
    scores, ids = index.search(q, k)
    return [(chunks[i], float(scores[0][n])) for n, i in enumerate(ids[0])]


def answer(question, results):
    """بيبعت السؤال مع الفقرات المسترجعة للموديل ويرجع الإجابة."""
    context = "\n\n".join(
        f"[المصدر: {c['source']}]\n{c['text']}" for c, _ in results
    )
    resp = client.responses.create(
        model=CHAT_MODEL,
        instructions=(
            "انت مساعد خدمة عملاء لمتجر كايرو ستور. "
            "جاوب على السؤال من المعلومات اللي تحت بس. "
            "لو الإجابة مش موجودة في المعلومات قول بوضوح إنك مش متأكد "
            "ووجّه العميل للخط الساخن 19999. جاوب بالعربي وباختصار."
        ),
        input=f"المعلومات:\n{context}\n\nالسؤال: {question}",
    )
    return resp.output_text


def main():
    docs = load_documents()
    if not docs:
        print("مفيش مستندات في فولدر data. حط ملفات .txt الاول.")
        return

    # نجهز القطع ونفتكر مصدر كل قطعة
    chunks = []
    for source, text in docs:
        for ch in chunk_text(text):
            chunks.append({"source": source, "text": ch})

    print(f"اتحمّل {len(docs)} مستندات، اتقسموا لـ {len(chunks)} قطعة.")
    print("بيبني الفهرس... (ثواني)")
    index = build_index(chunks)
    print("جاهز! اسأل أي سؤال عن المتجر، واكتب exit للخروج.\n")

    while True:
        try:
            q = input("سؤالك: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        results = retrieve(index, chunks, q)
        print("\n" + answer(q, results))
        print("\nالمصادر:")
        for c, score in results:
            print(f"  - {c['source']} (تشابه: {score:.2f})")
        print()


if __name__ == "__main__":
    main()
