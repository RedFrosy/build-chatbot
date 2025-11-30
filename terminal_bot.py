import os
import pickle
import gcsfs
import numpy as np
import pandas as pd
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from google.genai import types

PROJECT_ID = "build-blog-jkt"
LOCATION = "us-central1"
BUCKET_NAME = "bau-chatbot-data"
MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_NAME = "gemini-embedding-001"

console = Console()
resources = {"qna": None, "bau": None, "client": None}

def setup_system():
    with console.status("[bold green]Initializing System...[/bold green]", spinner="dots"):
        try:
            resources["client"] = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
            
            fs = gcsfs.GCSFileSystem(project=PROJECT_ID)
            with fs.open(f"{BUCKET_NAME}/vector_db.pkl", 'rb') as f:
                db = pickle.load(f)
                resources["qna"] = db["qna"]
                resources["bau"] = db["bau"]
        except Exception as e:
            console.print(f"[bold red]Startup Failed:[/bold red] {e}")
            exit()
    console.print(f"[bold blue]Ready![/bold blue] QnA: {len(resources['qna'])} | Themes: {len(resources['bau'])}")

def _get_vec(text):
    try:
        res = resources["client"].models.embed_content(model=EMBEDDING_NAME, contents=text)
        return res.embeddings[0].values
    except: return []

def _search_qna(vector):
    df = resources["qna"]
    sim = cosine_similarity([vector], np.stack(df['vector'].values))[0]
    indices = sim.argsort()[-3:][::-1] # Top 3
    results = [f"Score: {sim[i]:.4f} Q: {df.iloc[i]['question']}\nA: {df.iloc[i]['answer']}" for i in indices ] # if sim[i] > 0.55
    return "\n\n".join(results) if results else "Tidak ada data spesifik."

def _search_theme(vector):
    df = resources["bau"]
    sim = cosine_similarity([vector], np.stack(df['vector'].values))[0]
    idx = sim.argmax() # Top 1
    if sim[idx] > 0.55:
        return f"Topik: {df.iloc[idx]['theme']}\nIsi: {df.iloc[idx]['content']}"
    return "Tidak ada data tema."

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
    """

    console.print(f"[dim]   ⚙️  TOOL: Q='{pertanyaan_user}' | Topik='{topik_utama}'[/dim]")
    
    vec_qna = _get_vec(pertanyaan_user)
    vec_theme = _get_vec(topik_utama)
    result_qna = _search_qna(vec_qna)
    result_theme = _search_theme(vec_theme)
    print(result_qna)
    print(result_theme)
    
    return f"""
    [HASIL PENCARIAN QnA]
    {result_qna}
    
    [HASIL PENCARIAN TEMA]
    {result_theme}
    """

def main():
    setup_system()
    client = resources["client"]
    
    chat = client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(
            tools=[cari_data_kampus],
            temperature=0.3,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=False)
        )
    )

    console.print(Panel.fit("BAU Chatbot (GenAI SDK)\nKetik 'exit' untuk keluar.", border_style="blue"))

    while True:
        txt = Prompt.ask("\n[bold yellow]User[/bold yellow]")
        if txt.lower() in ['exit', 'quit']: break

        with console.status("Thinking...", spinner="dots"):
            try:
                prompt = f"""
                    Kamu adalah Asisten chatbot. Tugasmu adalah membantu menjawab pertanyaan pengguna terkait administrasi kampus
                    seperti pembayaran, SPP, SKS, denda, dispensasi, layanan BAU, dan informasi terkait keuangan atau perizinan mahasiswa.

                    Instruksi:
                    1. Jika informasi tidak ada di konteks internal, panggil tool: `cari_data_kampus(pertanyaan_user, topik_utama)` secara cerdas.
                    2. Jawab selalu dalam Bahasa Indonesia yang sopan, formal, dan ramah.
                    3. Jawaban harus ringkas (1-2 kalimat), jelas, dan mudah dipahami.
                    4. Jangan membuat informasi tambahan di luar data yang tersedia.
                    5. Jika data tidak ditemukan, sampaikan dengan sopan bahwa informasi tidak tersedia dan sarankan pengguna untuk menghubungi BAU secara resmi.

                    User: "{txt}"
                    """
                resp = chat.send_message(prompt)
                console.print(Panel(Markdown(resp.text), border_style="green"))
            except Exception as e:
                console.print(f"[red]Error:[/red] {e}")

if __name__ == "__main__":
    main()