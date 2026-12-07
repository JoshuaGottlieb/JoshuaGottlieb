# Joshua Gottlieb

**AI Engineer: agentic systems and LLM evaluation.** I build multi-agent LLM systems and measure whether they work: benchmarks with held-out test sets, baselines to beat, citation checks, and a cost on every model call.

Pittsburgh, PA (open to remote) · [LinkedIn](https://www.linkedin.com/in/joshua-gottlieb/) · M.S. Data Science, Pace University (4.0 GPA) · Agentic AI Program certificate, Carnegie Mellon University

---

## Featured: SEC Filing Research Agent

**[SEC-Filing-Research-Agent](https://github.com/JoshuaGottlieb/SEC-Filing-Research-Agent)** compares a company's 10-K and 10-Q filings across periods, ranks material changes, and writes a research brief in which every claim is backed by a verbatim quote from the filing.

| On the held-out test set | Agent | Single-prompt Claude Opus baseline |
|---|---|---|
| Claims not supported by their quotes | **0 of 58** | 14 of 56 (25%) |
| Claims citing the wrong period | **0 of 58** | 2 of 56 |

- **Design:** a deterministic LangGraph controller (code, not a model, decides the route), Tree-of-Thought search with a Claude Haiku generator and critic, and a fresh-context Claude Opus judge that sees only each claim and its quote.
- **Retrieval:** hybrid BM25 and dense search with cross-encoder reranking over SEC EDGAR filings; 44/48 recall@5 on the test set.
- **Evaluation:** a 130-item benchmark reviewed by a person, with separate tune and test splits.
- **Built to run under constraints:** per-run spending caps, a ledger of every model call's tokens, cost and latency, a replay cache, resumable runs, a Streamlit review app, and about 2,100 unit tests.

<img src="https://raw.githubusercontent.com/JoshuaGottlieb/SEC-Filing-Research-Agent/main/docs/images/architecture.svg" alt="SEC Filing Research Agent architecture" width="720">

---

## Selected projects

### LLMs and agents
- **[ModelBot](https://github.com/JoshuaGottlieb/TinyTroupeSimulation/tree/main/src/deliverable-03)**: a FastAPI app on Llama 3 8B that automates data preparation, model selection, tuning, and cross-validation in scikit-learn, then writes PDF reports for non-technical users. The [TinyTroupeSimulation](https://github.com/JoshuaGottlieb/TinyTroupeSimulation) repo also holds multi-agent persona simulations built with Microsoft TinyTroupe.
- **[Chatbot Credibility Scorer](https://github.com/JoshuaGottlieb/Chatbot-Credibility-Scorer)**: rates the credibility of websites a chatbot cites, using sentence-transformer embeddings and a neural network; 72.1% accuracy on six classes vs. 59.0% for an SVC baseline.

### Explainability and research
- **[SHAP Feature Selection](https://github.com/JoshuaGottlieb/SHAP-Feature-Selection)** (M.S. team capstone, presented at Pace's CS conference): one-pass MAX and SUM algorithms that use SHAP values to choose features. Across about 2,400 experiments, SHAP selection had the best test PR AUC in 24 of 50 dataset-model pairs, against 17 for mutual information, ReliefF, and mRMR combined.
- **[LIME and SHAP on heart-disease data](https://github.com/JoshuaGottlieb/MLI-LIME-SHAP)**: explaining four model types' mortality predictions.

### Deep learning and computer vision
- **[NYC taxi trip duration](https://github.com/JoshuaGottlieb/DL-NYC-Taxi)**: neural networks on up to 6.25M rides (R² = 0.82), with data drift analysis across pre- and post-COVID 2020 data.
- **[Transfer learning](https://github.com/JoshuaGottlieb/CV-Flowers-Transfer-Learning)** with VGG16, ResNet50, and InceptionV3.
- **[Facial recognition](https://github.com/JoshuaGottlieb/Facial-Recognition-with-Deepface)** with DeepFace, MediaPipe, and RetinaFace.
- **[Sketch-to-image generation](https://github.com/JoshuaGottlieb/Rest-of-the-Owl)** with a conditional GAN.

### Data engineering and analytics
- **[NY crime data in SQL](https://github.com/JoshuaGottlieb/NY-Crime-Data-SQL)**: NYPD arrest, complaint, and shooting data (2006–2023) cleaned into a SQL database.
- **[Airbnb graph analysis in Neo4j](https://github.com/JoshuaGottlieb/AirBnB-Neo4j)**: hosts, listings, and guests as a graph for recommendation and profiling.
- **[Anomaly detection](https://github.com/JoshuaGottlieb/Anomaly-Detection-SKLearn)** on unlabeled financial data with Isolation Forests and Gaussian Mixture Models.

---

## Tools I use

- **Agents and LLMs:** LangGraph, LangChain, MCP, Claude API, OpenAI API, Together AI, Pydantic
- **Evaluation and retrieval:** benchmark design, LLM-as-judge, BM25 and dense hybrid search, cross-encoder reranking, Chroma
- **ML:** PyTorch, TensorFlow, scikit-learn, XGBoost, SHAP, LIME, Hugging Face
- **Data and engineering:** Python, SQL, DuckDB, PostgreSQL, Neo4j, FastAPI, Streamlit, pytest, Git
