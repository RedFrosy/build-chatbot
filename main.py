import pickle
import gcsfs
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types
from datetime import datetime

PROJECT_ID = "build-blog-jkt"
LOCATION = "us-central1"
BUCKET_NAME = "bau-chatbot-data"
MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_NAME = "gemini-embedding-001"

resources = {"qna": None, "bau": None, "client": None}
app = FastAPI(title="BAU Chatbot API")
origins = [
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserQuery(BaseModel):
    text: str

def now_iso():
    return datetime.utcnow().isoformat()

def setup_system():
    try:
        resources["client"] = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
        fs = gcsfs.GCSFileSystem(project=PROJECT_ID)

        with fs.open(f"{BUCKET_NAME}/vector_db.pkl", 'rb') as f:
            db = pickle.load(f)
            resources["qna"] = db["qna"]
            resources["bau"] = db["bau"]

        print(f"[SYSTEM READY] QnA: {len(resources['qna'])} | Themes: {len(resources['bau'])}")

    except Exception as e:
        print(f"[ERROR] Failed loading system: {e}")

def _get_vec(text):
    try:
        res = resources["client"].models.embed_content(model=EMBEDDING_NAME, contents=text)
        return res.embeddings[0].values
    except:
        return []

def _search_qna(vector):
    df = resources["qna"]
    sim = cosine_similarity([vector], np.stack(df['vector'].values))[0]
    indices = sim.argsort()[-3:][::-1]
    return df.iloc[indices]

def _search_theme(vector):
    df = resources["bau"]
    sim = cosine_similarity([vector], np.stack(df['vector'].values))[0]
    idx = sim.argmax()
    return df.iloc[idx]

def cari_data_kampus(pertanyaan_user: str, topik_utama: str):
    """
    Performs a dual semantic retrieval from BAU (Badan Administrasi Umum) vector knowledge bases.

    This function serves as a unified semantic search tool that queries two independent 
    vector databases:  
    (1) A Q&A similarity database for retrieving question-answer pairs most relevant 
        to the user's input query.  
    (2) A thematic content database for retrieving consolidated text associated with 
        a classified administrative topic (theme).

    The function is intended to be used in an LLM-based retrieval-augmented generation (RAG) pipeline, 
    where the user's question has already undergone classification to determine its theme. 
    It then performs semantic embedding matching using Gemini-based embeddings and returns 
    both retrieval outputs in a formatted response suitable for further reasoning, synthesis, or summarization.

    Args:
        pertanyaan_user (str):  
            The natural-language question provided by the user (in Bahasa Indonesia).  
            Typically related to administrative topics such as pembayaran, SPP, SKS, 
            uang kuliah, prosedur administrasi, layanan BAU, or related inquiries.

        topik_utama (str):  
            The predefined administrative theme label derived from intent classification.  
            Must match one of the supported BAU operational topics (e.g., "SPP", "SKS", 
            "Dispensasi Pembayaran", "USP", dll.).

    Returns:
        str:  
            A formatted output string containing two sections:

                [HASIL PENCARIAN QnA]  
                    Top-ranked semantically similar Q&A pairs related to the user's question.

                [HASIL PENCARIAN TEMA]  
                    Concatenated knowledge text relevant to the detected BAU theme.

            This structure ensures clarity and allows downstream LLM components to differentiate 
            between question-specific retrieval and theme-level contextual information.

    Example:
        >>> cari_data_kampus(
                "Bagaimana cara membayar uang kuliah?",
                "SPP"
            )

        '[HASIL PENCARIAN QnA]\n
         1. Pertanyaan: Bagaimana cara melakukan pembayaran biaya kuliah? ...\n
         
         [HASIL PENCARIAN TEMA]\n
         SPP merupakan sistem pembayaran kuliah yang dilakukan ...'

    Notes:
        - Vector search uses Gemini embeddings for both semantic similarity and theme lookup.
        - The Q&A retrieval returns only top-ranked question-answer pairs based on cosine similarity.
        - The theme retrieval consolidates only the highest-relevance passages associated with the selected topic.
        - Designed for integration into an LLM agent workflow (RAG) for reasoning, summarization, or answer generation.

    Supported Use Cases:
        - Informasi biaya kuliah, pembayaran, dan mekanisme keuangan.
        - Aturan administrasi seperti cuti, dispensasi, double degree, batas waktu, dan layanan BAU terkait.
        - Pertanyaan bebas pengguna yang perlu dikontekstualisasi berdasarkan data regulasi kampus ISTTS.

    Supported Themes:
        - USP
        - SPP
        - SKS
        - Biaya Maju Sidang Tugas Akhir / Thesis
        - Biaya Perubahan Judul Tugas Akhir
        - Biaya Mengulang Mata Kuliah
        - Mekanisme Pembayaran S1 & D3 Reguler (sistem SKS)
        - Mekanisme Pembayaran S1 Sistem Paket
        - Mekanisme Pembayaran S1 Program Profesional Malam
        - Mekanisme Pembayaran Kelas Internasional
        - Mekanisme Pembayaran S2 Teknologi Informasi
        - Tata Cara Pembayaran Administrasi
        - Aturan Pengambilan SKS Minimum (sistem SKS)
        - Aturan Cuti Mahasiswa
        - Aturan Mahasiswa Double Degree
        - Biaya Keterlambatan
        - Dispensasi Pembayaran
        - Batas Waktu, Syarat, dan Langkah Pengajuan Dispensasi Pembayaran
        - Layanan Administrasi & Nomor Rekening
    """
    vec_q = _get_vec(pertanyaan_user)
    vec_t = _get_vec(topik_utama)

    qna = _search_qna(vec_q)
    theme = _search_theme(vec_t)

    result_qna = "\n\n".join([f"- {row['question']}\nJawaban: {row['answer']}" for _, row in qna.iterrows()])
    result_theme = f"Topik: {theme['theme']}\n{theme['content']}"

    return f"""
[HASIL PENCARIAN QNA]
{result_qna}

[HASIL PENCARIAN TEMA]
{result_theme}
"""

@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok", "time": now_iso()}

@app.post("/chat")
async def chat_api(request: UserQuery):
    user_txt = request.text

    prompt = f"""
Kamu adalah Asisten chatbot. Tugasmu adalah membantu menjawab pertanyaan pengguna terkait administrasi kampus
seperti pembayaran, SPP, SKS, denda, dispensasi, layanan BAU, dan informasi terkait keuangan atau perizinan mahasiswa.

Instruksi:
1. Jika informasi tidak ada di konteks internal, panggil tool: `cari_data_kampus(pertanyaan_user, topik_utama)` secara cerdas.
2. Jawab selalu dalam Bahasa Indonesia yang sopan, formal, dan ramah.
3. Jawaban harus ringkas (1-2 kalimat), jelas, dan mudah dipahami.
4. Jangan membuat informasi tambahan di luar data yang tersedia.
5. Jika data tidak ditemukan, sampaikan dengan sopan bahwa informasi tidak tersedia dan sarankan pengguna untuk menghubungi BAU secara resmi.

User: "{user_txt}"
"""

    chat = resources["client"].chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            tools=[cari_data_kampus],
            temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=False)
        )
    )

    response = chat.send_message(prompt)
    return {"response": response.text}


# === STARTUP ===
@app.on_event("startup")
async def startup_event():
    setup_system()
