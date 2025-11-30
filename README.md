# HermanAI Chatbot (University Admin Assistant)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009688?logo=fastapi)
![Google Cloud](https://img.shields.io/badge/Google_Cloud-Run-4285F4?logo=google-cloud)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED?logo=docker)

An intelligent RAG (Retrieval-Augmented Generation) chatbot designed to assist university students with administrative inquiries. It utilizes **Google Gemini 2.5 Flash** for reasoning and **Gemini Embeddings** for semantic search, hosted on **Google Cloud Run** for serverless scalability.

## 📖 Overview

This project solves the problem of repetitive administrative questions (e.g., tuition payments, SKS, academic leave) by providing instant, context-aware answers.

Unlike simple keyword search, this bot uses a **Dual-Retrieval Mechanism**:
1.  **Q&A Retrieval:** Searches a database of specific Question-Answer pairs for high-precision matches.
2.  **Theme Retrieval:** Searches a database of general policy documents to provide broader context if a specific answer isn't found.

## ✨ Key Features

* **Serverless Architecture:** Fully containerized and optimized to run on **Google Cloud Run**.
* **Dual-Vector Search:** Queries two independent vector sources (Q&A and Themes) simultaneously to ensure high relevance.
* **Google Vertex AI Integration:** Leverages the latest `google-genai` SDK for embedding and generation.
* [cite_start]**Interactive CLI:** Includes a rich terminal interface for local testing and debugging.
* [cite_start]**Cloud Storage Integration:** Loads vector databases (`.pkl`) directly from Google Cloud Storage (GCS) at startup.

## 🛠️ Tech Stack

* **Core:** Python 3.10, FastAPI, Uvicorn
* **AI/ML:** Google Vertex AI (Gemini 2.5 Flash), Scikit-Learn (Cosine Similarity), Pandas
* **Infrastructure:** Google Cloud Run, Google Cloud Storage, Docker
* **Tools:** Rich (for CLI UI)

## 📂 Project Structure

```text
├── main.py             # Production FastAPI backend (Cloud Run entry point)
├── terminal_bot.py     # Interactive CLI tool for local testing
├── build_db.py         # ETL pipeline: Reads CSVs -> Embeds -> Saves .pkl to GCS
├── requirements.txt    # Project dependencies
├── Dockerfile          # Container configuration for Cloud Run
├── test_local.py       # Unit test for vector similarity logic
└── test_qna_top3.py    # Unit test for Q&A ranking logic
