from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pypdf import PdfReader
import os
import pickle
import re
import requests


class RAGPipeline:
    def __init__(self, pdf_path):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chunks = []
        self.index = None

        self.load_pdf(pdf_path)
        self.create_or_load_index()

    # ---------------------------
    # Load + clean PDF
    # ---------------------------
    def load_pdf(self, pdf_path):
        reader = PdfReader(pdf_path)
        text = ""

        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"

        text = self.clean_text(text)
        self.chunks = self.chunk_text(text)

    def clean_text(self, text):
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    # ---------------------------
    # Section-based chunking
    # ---------------------------
    def chunk_text(self, text):
        sections = re.split(r'(Section \d+)', text)
        chunks = []

        for i in range(1, len(sections), 2):
            title = sections[i]
            content = sections[i + 1] if i + 1 < len(sections) else ""
            chunk = (title + " " + content).strip()

            if len(chunk) > 50:
                chunks.append(chunk)

        return chunks

    # ---------------------------
    # FAISS index
    # ---------------------------
    def create_or_load_index(self):
        if os.path.exists("faiss.index") and os.path.exists("chunks.pkl"):
            print("Loading existing index...")
            self.index = faiss.read_index("faiss.index")

            with open("chunks.pkl", "rb") as f:
                self.chunks = pickle.load(f)
        else:
            print("Creating new index...")
            embeddings = self.model.encode(
                self.chunks,
                normalize_embeddings=True
            )

            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(np.array(embeddings))

            faiss.write_index(self.index, "faiss.index")

            with open("chunks.pkl", "wb") as f:
                pickle.dump(self.chunks, f)

    # ---------------------------
    # Retrieve relevant chunks
    # ---------------------------
    def retrieve(self, query, k=5):
        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        D, I = self.index.search(np.array(query_vector), k)

        results = []
        for idx, score in zip(I[0], D[0]):
            results.append({
                "text": self.chunks[idx],
                "score": float(score)
            })

        return sorted(results, key=lambda x: x["score"], reverse=True)

    # ---------------------------
    # Call Ollama
    # ---------------------------
    def ask_ollama(self, prompt):
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi",
                "prompt": prompt,
                "stream": False
            }
        )

        return response.json()["response"]

    # ---------------------------
    # Generate final answer
    # ---------------------------
    def generate_answer(self, query):
        docs = self.retrieve(query)

        context = "\n\n".join([doc["text"] for doc in docs[:3]])

        prompt = f"""
You are a legal assistant.

Answer ONLY from the context below.
If not found, say "Not found in IPC".

Context:
{context}

Question:
{query}

Answer:
"""

        return self.ask_ollama(prompt)