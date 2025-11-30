import pandas as pd
import pickle
import gcsfs
import vertexai
from vertexai.language_models import TextEmbeddingModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

PROJECT_ID = "build-blog-jkt"
LOCATION = "us-central1"
BUCKET_NAME = "bau-chatbot-data"

print("1. Initializing AI...")
vertexai.init(project=PROJECT_ID, location=LOCATION)
model = TextEmbeddingModel.from_pretrained("text-embedding-004")

print(f"2. Loading Database from {BUCKET_NAME}...")
try:
    fs = gcsfs.GCSFileSystem(project=PROJECT_ID)
    with fs.open(f"{BUCKET_NAME}/vector_db.pkl", 'rb') as f:
        database = pickle.load(f)
    print("   Database Loaded!")
    
    df_qna = database["qna"]
    df_bau = database["bau"]
    
except Exception as e:
    print(f"   ERROR: Could not load database. Did you run build_db.py? {e}")
    exit()

def test_query(query):
    print(f"\n--- Testing Query: '{query}' ---")
    
    vector = model.get_embeddings([query])[0].values
    
    print("   Searching QnA...")
    qna_vectors = np.stack(df_qna['vector'].values)
    qna_scores = cosine_similarity([vector], qna_vectors)[0]
    best_qna_idx = qna_scores.argmax()
    print(f"   [Best QnA Match] Score: {qna_scores[best_qna_idx]:.4f}")
    print(f"   Question: {df_qna.iloc[best_qna_idx]['question']}")
    print(f"   Answer:   {df_qna.iloc[best_qna_idx]['answer']}")

    print("\n   Searching Themes...")
    bau_vectors = np.stack(df_bau['vector'].values)
    bau_scores = cosine_similarity([vector], bau_vectors)[0]
    best_bau_idx = bau_scores.argmax()
    print(f"   [Best Theme Match] Score: {bau_scores[best_bau_idx]:.4f}")
    print(f"   Theme:   {df_bau.iloc[best_bau_idx]['theme']}")
    print(f"   Content: {df_bau.iloc[best_bau_idx]['content'][:100]}...")

test_query("Kapan batas pembayaran UKT?")