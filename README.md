# 🎓 YouTube Knowledge Retrieval Engine (RAG Pipeline)

An end-to-end Retrieval-Augmented Generation (RAG) application designed to convert massive YouTube educational playlists into a highly accurate, hallucination-resistant vector search engine. 

Built to streamline rigorous engineering coursework by instantly mapping technical queries to exact video timestamps and transcript contexts, bypassing hours of manual video scrubbing.

## 🚀 Live Demonstrations

### 1. Syllabus Gap Analysis
The engine evaluates massive blocks of syllabus text against the vector database, strictly detailing which topics are covered and explicitly listing what the playlist is missing to prevent AI hallucinations.
<div align="center">
  <img src="https://github.com/Satvik524/Youtube-syllabus-engine/blob/main/images/demo.png" alt="Syllabus Input" width="800"/>
  <br/>
  <img src="https://github.com/Satvik524/Youtube-syllabus-engine/blob/main/images/demo2.png" alt="Gap Analysis Output" width="800"/>
</div>

### 2. Dynamic Timestamp Retrieval
The AI extracts precise conceptual data (e.g., CMRR derivations, practice questions) and generates dynamically linked markdown URLs to jump the user to the exact second a concept is taught.
<div align="center">
  <img src="https://github.com/Satvik524/Youtube-syllabus-engine/blob/main/images/demo3.png" alt="Timestamp Retrieval" width="800"/>
</div>

## 🧠 Core Architecture & Features
* **Custom RAG Pipeline:** Chunks and embeds YouTube transcripts into a local persistent ChromaDB vector database.
* **Hallucination-Resistant LLM:** Utilizes Gemini 2.5 Flash with strict prompt engineering rules to guarantee the AI answers *only* using the provided database context.
* **Network & Extraction Resilience:** Engineered with local JSON caching, custom API rate-limiters, and dynamic User-Agent headers to safely extract large playlists without triggering YouTube network blocks or rate limits.
* **Session State Management:** Built a robust Streamlit UI that maintains database connections and chat history seamlessly across user interactions and app reruns.

## 🛠️ Tech Stack
* **Frontend:** Streamlit
* **Vector Database:** ChromaDB (Persistent Local Store)
* **LLM & Embeddings:** Google Gemini API (`gemini-2.5-flash`, `gemini-embedding-001`)
* **Data Extraction & Processing:** `yt-dlp`, `youtube-transcript-api`

## 💻 How to Run Locally

**1. Clone the repository:**
```bash
git clone https://github.com/Satvik524/Youtube-syllabus-engine.git
cd Youtube-syllabus-engine
```
**2. Create and activate a virtual environment (Recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```
**3. Install dependencies:**
```bash
pip install -r requirements.txt
```
**4. Add your API Key:**

Create a .env file in the root directory and add your Google Gemini API key
```bash
GEMINI_API_KEY="your_api_key_here"
```
**5. Launch the Engine:**
```bash
streamlit run app.py
```


