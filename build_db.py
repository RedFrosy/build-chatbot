import pandas as pd
import pickle
import gcsfs
from google import genai

# --- SETUP ---
PROJECT_ID = "build-blog-jkt"  # Your Project ID
LOCATION = "us-central1"
BUCKET_NAME = "bau-chatbot-data" # Your Bucket Name

# Initialize GenAI Client (New SDK)
print(f"Initializing Google GenAI Client for {PROJECT_ID}...")
client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

def get_embedding(text):
    try:
        if pd.isna(text) or text == "": 
            return []
        
        text = str(text)
        
        # New SDK Call
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=text
        )
        return result.embeddings[0].values
    except Exception as e:
        print(f"Error embedding '{text}': {e}")
        return []

print("--- BUILDING DATABASE ---")

# 1. Load CSVs (Handle ; or , automatically)
print(f"1. Reading CSV files from gs://{BUCKET_NAME}...")
try:
    # Use python engine and semicolon separator
    # 'on_bad_lines' skips lines that have too many/few separators
    print("1")
    df_qna = pd.read_csv(f"gs://{BUCKET_NAME}/qna.csv", sep=";", on_bad_lines='skip')
    print("1")
    df_bau = pd.read_csv(f"gs://{BUCKET_NAME}/bau.csv", sep=";", on_bad_lines='skip')
    print("1")
    
    # Clean column names (strip whitespace and lower case)
    df_qna.columns = df_qna.columns.str.strip().str.lower()
    df_bau.columns = df_bau.columns.str.strip().str.lower()
    
    print(f"   - QnA Columns Found: {list(df_qna.columns)}")
    print(f"   - Theme Columns Found: {list(df_bau.columns)}")
    
    print(f"   - QnA Loaded: {len(df_qna)} rows")
    print(f"   - Theme Loaded: {len(df_bau)} rows")

except Exception as e:
    print(f"CRITICAL ERROR: Could not read CSVs. {e}")
    exit()

# 2. Vectorize
print("2. Generating Embeddings (Using gemini-embedding-001)...")

# Check if 'question' exists in QnA
if 'question' in df_qna.columns:
    df_qna['vector'] = df_qna['question'].apply(get_embedding)
else:
    print(f"CRITICAL ERROR: 'question' column missing in qna.csv. Found: {df_qna.columns}")
    # Fallback: Try to use the first column if 'question' is missing
    first_col = df_qna.columns[0]
    print(f"   -> Using first column '{first_col}' as question...")
    df_qna['vector'] = df_qna[first_col].apply(get_embedding)
    df_qna['question'] = df_qna[first_col] # standardization

# Check if 'theme' exists in BAU
if 'theme' in df_bau.columns:
    df_bau['vector'] = df_bau['theme'].apply(get_embedding)
else:
    print(f"CRITICAL ERROR: 'theme' column missing in bau.csv. Found: {df_bau.columns}")
    # Fallback: Try to use the first column
    first_col = df_bau.columns[0]
    print(f"   -> Using first column '{first_col}' as theme...")
    df_bau['vector'] = df_bau[first_col].apply(get_embedding)
    df_bau['theme'] = df_bau[first_col] # standardization

# 3. Save as a "Pickle"
database = {
    "qna": df_qna,
    "bau": df_bau
}

print("3. Saving to Cloud Storage...")
try:
    fs = gcsfs.GCSFileSystem(project=PROJECT_ID)
    with fs.open(f"{BUCKET_NAME}/vector_db.pkl", 'wb') as f:
        pickle.dump(database, f)
    print(f"SUCCESS! Database saved to gs://{BUCKET_NAME}/vector_db.pkl")
except Exception as e:
    print(f"Error saving database: {e}")