import pickle
import gcsfs
import vertexai
from vertexai.language_models import TextEmbeddingModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd

PROJECT_ID = "build-blog-jkt"
LOCATION = "us-central1"
BUCKET_NAME = "bau-chatbot-data" 

print("1. Initializing Vertex AI...")
vertexai.init(project=PROJECT_ID, location=LOCATION)
model = TextEmbeddingModel.from_pretrained("gemini-embedding-001")

print(f"2. Loading Database from gs://{BUCKET_NAME}/vector_db.pkl...")
try:
    fs = gcsfs.GCSFileSystem(project=PROJECT_ID)
    with fs.open(f"{BUCKET_NAME}/vector_db.pkl", 'rb') as f:
        database = pickle.load(f)
    
    df_qna = database["qna"]
    print(f"   Success! Loaded {len(df_qna)} QnA pairs.")
    
except Exception as e:
    print(f"   CRITICAL ERROR: Could not load database. {e}")
    exit()

def get_top_3_qna(query):
    print(f"\n--- Searching Top 3 for: '{query}' ---")
    
    query_vector = model.get_embeddings([query])[0].values
    
    db_vectors = np.stack(df_qna['vector'].values)
    scores = cosine_similarity([query_vector], db_vectors)[0]
    
    top_3_indices = scores.argsort()[-3:][::-1]
    
    for i, idx in enumerate(top_3_indices):
        score = scores[idx]
        row = df_qna.iloc[idx]
        print(f"\n   [Rank {i+1}] (Score: {score:.4f})")
        print(f"   Q: {row['question']}")
        print(f"   A: {row['answer']}")

test_questions = [
    "Bagaimana cara bayar UKT?",
    "Apa sanksi jika terlambat bayar?",
    "Dimana lokasi BAU?",
    "Bagaimana jika saya melewatkan jadwal pembayaran?"
]

for q in test_questions:
    get_top_3_qna(q)