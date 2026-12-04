# ⚖️ AI Contract Clause Analyzer (Project 26)

An AI-powered legal decision-support dashboard that compares incoming third-party contract clauses against approved organizational benchmarks using **Retrieval-Augmented Generation (RAG)**, **Few-Shot Prompting**, and **Responsible AI Guardrails**.

## ✨ Key Features
- **Semantic Clause Retrieval (RAG):** Uses TF-IDF vectorization and Cosine Similarity (`rag_engine.py`) to retrieve the closest matching standard clause from `approved_clauses.json`.
- **Structured Risk Analysis:** Evaluates clauses using **Gemini 3.5 Flash-Lite** with a Six-Element System Prompt and Few-Shot exemplars to output:
  1. Clause Classification & Risk Rating
  2. Side-by-Side Comparison Against Standard Benchmarks
  3. Flagged Unusual / High-Risk Language
  4. Plain-English Key Obligations & Liabilities
  5. Recommended Redline / Fallback Positions
- **Responsible AI & Human-in-the-Loop Controls:** Displays raw reference benchmarks alongside AI outputs, enforces input validation and low-similarity warnings, includes a mandatory legal disclaimer, and exports an auditable JSON review log upon human sign-off.

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **LLM & SDK:** Google Gemini (`google-genai`)
- **Retrieval Engine:** Scikit-Learn (`TfidfVectorizer` + `cosine_similarity`)
- **Language:** Python 3.10+

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Ahrustimg/AI-Contract-Clause-Analyzer.git](https://github.com/Ahrustimg/AI-Contract-Clause-Analyzer.git)
   cd AI-Contract-Clause-Analyzer
