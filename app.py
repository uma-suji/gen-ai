
from flask import Flask
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import os


load_dotenv()

app = Flask(__name__)


genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
llm = genai.GenerativeModel("gemini-2.5-flash")


df = pd.read_csv("qa_data (1).csv")
docs = [f"Q: {q}\nA: {a}" for q, a in zip(df.question, df.answer)]


embedder = SentenceTransformer("all-MiniLM-L6-v2")
emb = embedder.encode(docs)

index = faiss.IndexFlatL2(emb.shape[1])
index.add(emb)


def rag(query):
    _, idx = index.search(embedder.encode([query]), 1)
    context = docs[idx[0][0]]

    prompt = f"""
Answer ONLY from the context below.
If not found, say: No relevant Q&A found.

Context:
{context}

Question: {query}
"""
    return llm.generate_content(prompt).text.strip()


if __name__ == "__main__":
    print(" RAG Q&A System (type 'exit' to quit)\n")

    while True:
        query = input("Ask your question: ")

        if query.lower() == "exit":
            print(" goodbye...")
            break

        answer = rag(query)
        print("answer\n")
        print(answer)

      
