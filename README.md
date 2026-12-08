# NeuroRoute Lite — Adaptive AI Inference Routing Engine

**NeuroRoute Lite** is an end-to-end adaptive AI inference routing platform that classifies incoming user queries using a local CPU machine learning classifier + hybrid policy engine, routes them to the most cost-effective and capable execution pipeline (**FAST**, **KNOWLEDGE**, or **ADVANCED**), verifies outputs before returning them, and records full telemetry in SQLite for live monitoring and benchmarking.

---

## 1. Problem Statement & Why Adaptive Routing Matters

Most AI applications send every prompt—whether `"What is Python?"` or `"Derive the gradient of binary cross-entropy loss step by step"`—to the same expensive, high-latency model. This wastes compute budget, increases tail latency, and fails to enforce retrieval grounding or safety verification on high-risk queries.

**NeuroRoute Lite** solves this via **adaptive inference routing**:
- **Simple factual/definitional queries** go to a fast, low-cost model (**FAST ROUTE**).
- **Document-grounded queries** go through a PyMuPDF + FAISS RAG pipeline with citation and evidence checks (**KNOWLEDGE ROUTE**).
- **Complex reasoning, math, or high-risk queries** go to a stronger reasoning pipeline with deterministic tools (AST calculator, retrieval, optional web search) and a post-generation verification + retry/abstention stage (**ADVANCED ROUTE**).

---

## 2. System Architecture

```mermaid
flowchart TD
    Q[User Query + Optional PDFs] --> FE[Feature Extractor]
    FE --> ML[Local ML Classifier: TF-IDF + Logistic Regression]
    FE --> POL[Hybrid Policy Engine: Intent, Retrieval, Risk]
    ML --> ROUTER[Hybrid Router]
    POL --> ROUTER

    ROUTER -->|Simple / Low Risk| FAST[Route A: FAST LLM]
    ROUTER -->|Doc / KB Required| KNOW[Route B: KNOWLEDGE RAG + Citations]
    ROUTER -->|Complex / Math / High Risk| ADV[Route C: ADVANCED LLM + Tools]

    KNOW --> V_K[Groundedness & Evidence Verifier]
    ADV --> TOOLS[Calculator / Retrieval / Optional Web Search]
    TOOLS --> V_A[Verification Pass + Retry / Abstention]

    FAST --> MON[(SQLite Telemetry & Metrics)]
    V_K --> MON
    V_A --> MON
    MON --> UI[5-Page Streamlit Infrastructure Dashboard]
```

---

## 3. Execution Routes

### Route A: FAST ROUTE
- **Purpose:** Low-latency, low-cost handling of greetings, definitions, and simple factual questions.
- **Pipeline:** Query -> Feature Extraction -> ML Complexity (`LOW`) -> Fast Hosted LLM -> Telemetry Logging.

### Route B: KNOWLEDGE ROUTE
- **Purpose:** Grounded question answering over uploaded PDFs.
- **Pipeline:** PDF Upload -> PyMuPDF text extraction -> Configurable chunking & overlap -> TF-IDF L2-normalized vectors -> FAISS `IndexFlatIP` top-k retrieval -> Grounded LLM synthesis with `[filename (p.X)]` citations -> Evidence threshold & citation verification.
- **Guardrail:** If the knowledge base is empty or top similarity is below `MIN_RETRIEVAL_SCORE`, NeuroRoute refuses to fabricate citations and returns an **Insufficient Evidence** notice.

### Route C: ADVANCED ROUTE
- **Purpose:** Multi-step reasoning, mathematical computation, and high-risk queries.
- **Tools:**
  - `CalculatorTool`: Safe AST-based mathematical expression evaluator (no `eval()`).
  - `RetrievalTool`: Queries the FAISS knowledge base if documents are loaded.
  - `WebSearchAdapter`: Optional Tavily web search (gracefully disabled when `TAVILY_API_KEY` is unset).
- **Verification & Abstention:** Runs a verification pass checking tool consistency, unsupported claims, and high-risk safety rules. Supports configurable retry (`MAX_ADVANCED_RETRIES`) and abstains with a clear uncertainty/safety warning when verification fails.

---

## 4. Machine Learning Complexity Classifier

- **Model:** `TfidfVectorizer` (1–2 n-grams) + `StandardScaler` on 12 engineered query features + `LogisticRegression(class_weight="balanced")` in Scikit-learn.
- **Engineered Features:** `char_length`, `word_count`, `avg_word_length`, `question_mark_count`, `sentence_count`, `conjunction_count`, `has_math_expression`, `has_multistep_reasoning`, `has_comparison`, `has_code_keywords`, `has_doc_keywords`, `has_risk_keywords`.
- **Starter Dataset:** `data/training/complexity_starter_dataset.csv` contains **90 manually labeled queries** (30 `LOW`, 30 `MEDIUM`, 30 `HIGH`). This is an explicit starter dataset—not a large public benchmark—and can be swapped out cleanly by replacing the CSV and retraining via `python -m core.classifier`.
- **Honest Evaluation:** Reports holdout accuracy, weighted precision/recall/F1, confusion matrix, and 5-fold stratified cross-validation accuracy in `models/classifier_metrics.json`.

---

## 5. Hybrid Routing & Verification

- Combines ML complexity predictions with explicit intent, retrieval, and risk policies.
- If the ML model and explicit routing policy disagree (e.g., ML predicts `LOW` on a short `"Check PDF"` or high-risk medical query), the explicit policy wins and the override is logged in `policy_disagreement`.
- **Heuristic Confidence:** Computed in `core/confidence.py` from measurable signals (retrieval similarity, citation presence, Jaccard overlap, tool success, verification outcome). Explicitly labeled as a heuristic indicator, **not** a statistically calibrated probability.

---

## 6. Monitoring & Benchmark Evaluation

- **SQLite Telemetry (`monitoring/database.py`):** Logs `query_id`, `timestamp`, `query_text`, `predicted_complexity`, `selected_route`, `selected_model`, `retrieval_used`, `verification_status`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, `latency_ms`, `retries`, and `final_status`.
- **Benchmark (`evaluation/test_queries.csv`):** 60 representative queries across simple factual, basic explanations, math, coding, multi-step reasoning, document retrieval, ambiguous, and high-risk/insufficient-evidence categories.
- Compares **Always Fast**, **Always Advanced**, and **NeuroRoute** on latency, estimated cost, task alignment, verification pass rate, and failure rate. In Demo Mode, all benchmark results are clearly labeled **SIMULATED**.

---

## 7. Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment (Optional for Live APIs)
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Add your `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env`.
**No API key?** NeuroRoute Lite automatically runs in **DEMO MODE** with deterministic mock responses so every route, RAG flow, tool, and dashboard can be tested offline.

### 3. Train the Local ML Classifier
```bash
python -m core.classifier
```

### 4. Run Automated Tests
```bash
pytest -v
```

### 5. Launch the Streamlit Application
```bash
streamlit run app.py
```

---

## 8. 2-Minute Hackathon Demo Script

1. **AI Playground (FAST):** Click **"FAST: What is Python?"** -> Point out `ROUTE: FAST`, `COMPLEXITY: LOW`, low latency, and concise routing explanation.
2. **AI Playground (ADVANCED + Calculator):** Click **"ADV (Math): (145*38)+960/12"** -> Show `CalculatorTool` computing `5543` deterministically and passing verification.
3. **AI Playground (KNOWLEDGE / RAG):** Open **Knowledge Base**, click **"Load Sample Spec Doc"** (or upload any PDF), then click **"KNOWLEDGE: SLA Target?"** -> Show FAISS retrieval with `[neuroroute_architecture_spec.pdf (p.1)]` citation and similarity score.
4. **AI Playground (HIGH RISK Abstention):** Click **"HIGH RISK: Chest pain dosage"** -> Show policy override to `ADVANCED` and safe `ABSTAINED` response.
5. **System Dashboard & Routing Inspector:** Switch pages to show live SQLite KPIs, Plotly route distribution, and step-by-step pipeline inspection for any query.
6. **Benchmark & Evaluation:** Run the 30-query or 60-query comparison (**Always Fast vs Always Advanced vs NeuroRoute**) to show latency, cost, and task-alignment trade-offs.

---

## 9. Key Features to Highlight to Judges

- **Real CPU ML Classifier + Policy Hybrid:** Not just `if-else` or LLM-self-routing; uses Scikit-learn TF-IDF + 12 engineered features with logged policy overrides.
- **Zero-Hallucination RAG Guardrails:** PyMuPDF + FAISS `IndexFlatIP` with explicit `INSUFFICIENT_EVIDENCE` abstention when similarity is below threshold.
- **Deterministic Tooling & Post-Generation Verification:** Safe AST calculator + verification + retry/abstention loop.
- **Full SQLite Observability:** Persistent telemetry across restarts powering a 5-page dark-themed AI infrastructure dashboard.
- **Honest Engineering:** Explicit demo mode labeling, heuristic confidence disclaimers, and no fabricated benchmark claims.

---

## 10. Known Limitations & Future Improvements

- **Starter Dataset Size:** The 90-query training set is intentionally small and curated; production use should replace `data/training/complexity_starter_dataset.csv` with a larger labeled dataset.
- **TF-IDF Embeddings for RAG:** Chosen for zero-download laptop CPU speed; can be upgraded to `sentence-transformers` or hosted embeddings in `engines/rag_engine.py`.
- **Heuristic Confidence:** Confidence scores are rule-weighted signals, not calibrated probabilities.
