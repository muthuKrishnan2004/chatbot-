from flask import Flask, request, jsonify
from flask import render_template
from rag_pipeline import RAGPipeline
import requests

app = Flask(__name__)

# ✅ Use ONE consistent path
rag = RAGPipeline("data/ipc.pdf")


# -------------------------------
# Ollama call
# -------------------------------
def ask_ollama(prompt):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "phi",
                "prompt": prompt,
                "stream": False
            }
        )
        return response.json()["response"]

    except Exception as e:
        return f"Error: {str(e)}"


# -------------------------------
# API route
# -------------------------------
@app.route("/")
def home():
    return render_template("Home.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    query = data.get("query")

    if not query:
        return jsonify({"error": "Query required"}), 400

    # ✅ FIX: extract text correctly
    context_chunks = rag.retrieve(query)
    

    prompt = f"""
You are a legal assistant.

STRICT RULES:
1. Answer ONLY from the context below
2. DO NOT add any external knowledge
3. DO NOT invent section numbers
4. If answer is not clearly in context, say: "Not found in IPC document"

Context:
{context}

Question:
{query}

Answer:
"""

    answer = ask_ollama(prompt)

    return jsonify({
        "query": query,
        "answer": answer
    })


# -------------------------------
# RUN ONLY FLASK
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)