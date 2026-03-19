<div align="center">

# Aarav Shah

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&size=18&pause=1000&color=6E40C9&center=true&vCenter=true&width=600&lines=RAG+pipelines+%C2%B7+LLM+evaluation+%C2%B7+Neural+retrieval;Distributed+training+%C2%B7+PyTorch+DDP+%C2%B7+MLflow;Causal+inference+%C2%B7+A%2FB+testing+%C2%B7+Drift+detection;FastAPI+%C2%B7+Go+%C2%B7+TypeScript+%C2%B7+Production+ML+systems;From+model+architecture+to+deployed+API)](https://git.io/typing-svg)

</div>

---

## About Me

I build ML systems end-to-end — from retrieval pipeline design and LLM evaluation to distributed training infrastructure and production serving. My current focus is on RAG evaluation tooling and neural retrieval systems, specifically quantifying pipeline quality before anything reaches production. I work across the full stack when the system demands it: FastAPI backends, Go job queues, real-time frontends. Every project here runs, ships, and has real eval metrics attached to it.

---

## 🛠 Tech Stack

**ML / AI**

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4?style=for-the-badge&logo=xgboost&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge&logoColor=white)
![EconML](https://img.shields.io/badge/EconML-5C2D91?style=for-the-badge&logoColor=white)

**Languages**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Go](https://img.shields.io/badge/Go-00ADD8?style=for-the-badge&logo=go&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-4479A1?style=for-the-badge&logo=postgresql&logoColor=white)

**Backend & Infra**

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?style=for-the-badge&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?style=for-the-badge&logo=grafana&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)

**Tools**

![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

---

## 🚀 Featured Projects

### 🔍 [RAGScope](https://github.com/ashah5123/ragscope)
> **Automated benchmarking and evaluation framework for RAG pipelines**

RAGScope provides a reproducible, quantitative harness for comparing RAG configurations across chunking strategies, embedding models, retriever architectures, and LLMs before any pipeline reaches production. Evaluation runs are fully parameterized and logged against standard metrics — BLEU, ROUGE, context recall, faithfulness — enabling controlled ablation across pipeline components. Built on LangChain with support for multiple vector DB backends, it treats RAG evaluation as a first-class engineering concern rather than an afterthought.

`Python` `LangChain` `FAISS` `Vector DBs` `LLM Evaluation` `BLEU` `ROUGE` `HuggingFace`

---

### 🧭 [Atlas Search](https://github.com/ashah5123/atlas-search)
> **Two-stage neural retrieval system with LambdaRank reranking on MS MARCO**

Atlas Search implements a full retrieval stack: dense first-stage retrieval using FAISS with a trained SentenceTransformer bi-encoder, followed by feature-based Learning-to-Rank reranking via LightGBM LambdaRank, with an optional cross-encoder and stacked reranking stage. The system includes full MRR@10 / nDCG evaluation against the MS MARCO passage ranking benchmark, per-stage inference latency benchmarking, and a FastAPI serving layer. Retrieval quality and latency tradeoffs are measurable at each stage of the pipeline.

`Python` `FAISS` `SentenceTransformers` `LightGBM` `LambdaRank` `Neural Retrieval` `FastAPI` `MS MARCO`

---

### 🧪 [ExperimentIQ](https://github.com/ashah5123/experimentiq)
> **Production-grade A/B testing and causal inference engine**

ExperimentIQ handles the full experiment lifecycle from sequential testing with O'Brien-Fleming alpha spending bounds to CUPED variance reduction for improved statistical power on high-noise metrics. Beyond frequentist A/B, it exposes causal forest estimation via EconML, Double ML for heterogeneous treatment effects, and Synthetic Control for time-series quasi-experiments. A FastAPI backend surfaces experiment configuration and results, with a Streamlit dashboard backed by Plotly for live monitoring of p-values, uplift estimates, and stopping criteria.

`Python` `EconML` `Causal Forest` `Double ML` `CUPED` `Sequential Testing` `FastAPI` `Streamlit`

---

### 🛡️ [DriftGuard-ML](https://github.com/ashah5123/driftguard-ml)
> **Production ML system for automated drift detection and self-healing model retraining**

DriftGuard-ML implements a fully automated validate → drift-check → retrain → commit → serve loop orchestrated entirely on GitHub Actions, with zero paid services. Drift is quantified using PSI and KS statistics against reference distributions; data quality gates run through Great Expectations before any retraining is triggered. sklearn and XGBoost pipelines are retrained on drift detection, versioned as git artifacts, and hot-swapped into a FastAPI inference service — turning model maintenance from a manual process into a monitored, auditable pipeline.

`Python` `PSI` `KS Test` `Great Expectations` `XGBoost` `FastAPI` `GitHub Actions` `MLOps`

---

### ⚡ [ScaleTrain](https://github.com/ashah5123/scaletrain)
> **Production-oriented ML training infrastructure with distributed training and experiment tracking**

ScaleTrain provides a clean, opinionated training framework that scales from single-process to multi-GPU distributed training via PyTorch DDP without changing the training contract. MLflow is integrated at the run level for metric logging, hyperparameter capture, and model artifact versioning, enabling reproducible experiment comparison across hardware configurations. A FastAPI inference service and Docker support complete the path from training run to served model, with strict separation between training, data, tracking, and inference concerns.

`Python` `PyTorch` `PyTorch DDP` `Distributed Training` `MLflow` `FastAPI` `Docker`

---

### 🔥 [Taskfire](https://github.com/ashah5123/taskfire)
> **Self-hosted background job processing system with DAG orchestration and real-time observability**

Taskfire is a full-stack background job system: jobs are submitted via a typed REST API, persisted in PostgreSQL, and dispatched through a Redis sorted-set priority queue to a pool of dynamically-scaling Go goroutines. DAG-based dependency enforcement ensures correct execution ordering, with exponential backoff retry semantics on failure and a dead-letter queue for terminal failures. A React 18 WebSocket dashboard provides live visibility into queue depth, worker utilization, and throughput; Prometheus scrapes `/metrics` on a 10-second interval with 15-day TSDB retention, Grafana-ready out of the box.

`Go` `PostgreSQL` `Redis` `DAG` `Goroutines` `Prometheus` `Grafana` `React 18` `WebSockets`

---

### 🤝 [CodeCollab](https://github.com/ashah5123/codecollab)
> **Real-time collaborative code editor with conflict-free multiplayer editing**

CodeCollab delivers a live, multi-user code editing experience with real-time cursor synchronization, conflict-free collaborative editing, and syntax highlighting over a WebSocket-based multiplayer architecture. The system handles concurrent edits without locking, keeping editor state consistent across all connected clients in real time.

`TypeScript` `WebSockets` `Real-time` `Collaborative Editing` `Syntax Highlighting`

---

## 📊 GitHub Stats

<div align="center">

![Aarav's GitHub Stats](https://github-readme-stats.vercel.app/api?username=ashah5123&theme=tokyonight&hide_border=true&show_icons=true&count_private=true)

![Top Languages](https://github-readme-stats.vercel.app/api/top-langs/?username=ashah5123&layout=compact&theme=tokyonight&hide_border=true)

![GitHub Streak](https://streak-stats.demolab.com?user=ashah5123&theme=tokyonight&hide_border=true)

</div>

---

<div align="center">

*Good systems are boring to operate and interesting to build.*

If any of these projects are useful to you, a ⭐ goes a long way.

</div>
