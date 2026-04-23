# H&M Real-Time Personalized Recommender

A production-grade recommender system built on the [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset. This project walks through the full ML lifecycle — from raw feature engineering to real-time inference — following the **Feature/Training/Inference (FTI)** architecture pattern.

<p align="center">
  <img src="assets/system_architecture.png" alt="System Architecture" width="700">
</p>

## What This Project Covers

- **Feature engineering** with [Polars](https://pola.rs/) on 31M+ H&M transactions across 105k articles and 137k customers
- **Two-tower network** to learn user and item embeddings in a shared vector space
- **4-stage recommender design**: candidate retrieval → filtering → ranking → re-ranking
- **MLOps** with [Hopsworks AI Lakehouse](https://rebrand.ly/homepage-github) for feature store and model registry
- **Deployment** to Kubernetes via [KServe](https://kserve.github.io/website/) and [Hopsworks Serverless](https://rebrand.ly/serverless-github)
- **LLM re-ranking** layer built on top of the classical pipeline (Module 5)
- **Streamlit UI** to demo recommendations end-to-end

<p align="center">
  <img src="assets/4_stage_recommender_architecture.png" alt="4-Stage Architecture" width="400" style="display: inline-block; margin-right: 20px;">
  <img src="assets/two_tower_embedding_model.png" alt="Two-Tower Model" width="400" style="display: inline-block;">
</p>

## Live Demo

A deployed version of the Streamlit app is available here:
[**💻 H&M Recommender Demo**](https://decodingml-hands-on-personalized-recommender.streamlit.app/)

> [!NOTE]
> The demo runs in 0-cost mode and scales to zero when idle. On first load, give it a minute or two to spin up.

<p align="center">
  <img src="assets/ui_example.png" alt="UI Example" width="800">
</p>

## Project Structure

```
.
├── notebooks/              # Jupyter notebooks — one per pipeline stage
│   ├── 1_fp_computing_features.ipynb
│   ├── 2_tp_training_retrieval_model.ipynb
│   ├── 3_tp_training_ranking_model.ipynb
│   ├── 4_ip_computing_item_embeddings.ipynb
│   ├── 5_ip_creating_deployments.ipynb
│   ├── 6_scheduling_materialization_jobs.ipynb
│   └── 7_ip_creating_deployments_llm_ranking.ipynb
├── recsys/                 # Core recommender system package
│   ├── config.py           # Configuration and settings
│   └── training/           # Training pipeline logic
├── tools/                  # Utility scripts
├── streamlit_app.py        # Streamlit app entry point
├── .env.example            # Environment variable template
├── Makefile                # Dev commands
└── pyproject.toml          # Project dependencies
```

## Getting Started

See [INSTALL_AND_USAGE.md](INSTALL_AND_USAGE.md) for a full walkthrough covering environment setup, credentials, and running each pipeline stage.

### Local Reproduction Without Hopsworks

This repository now supports a fully local workflow that stores engineered features and trained models under `artifacts/local/` instead of using Hopsworks.

Run:

```bash
make install
make build-local-artifacts
make start-ui
```

Notes:
- `make build-local-artifacts` runs local feature engineering, retrieval training, ranking training, and candidate embedding generation.
- `make start-ui` launches the Streamlit app against the local artifacts by default.
- Hopsworks notebooks and integration code are still present as reference material from the original course, but they are no longer required to reproduce the project.

### Prerequisites

| Category   | Details |
|------------|---------|
| **Language** | Python 3.11+ |
| **Skills** | Basic Python and ML familiarity |
| **Hardware** | Any modern laptop — no GPU required |
| **Compute** | Local, Google Colab, or GitHub Actions all supported |

### Costs

- **Modules 1–4**: Completely free (Hopsworks free tier)
- **Module 5** *(optional)*: small Gemini API cost depending on usage

## Module Breakdown

| Module | Topic | Notebooks |
|--------|-------|-----------|
| 1 | System design — 4-stage architecture & two-tower network | *(reading only)* |
| 2 | Feature pipeline with Hopsworks feature store | `1_fp_computing_features.ipynb` |
| 3 | Training the retrieval & ranking models | `2_tp_training_retrieval_model.ipynb`, `3_tp_training_ranking_model.ipynb` |
| 4 | Inference pipeline & real-time deployment | `4_ip_computing_item_embeddings.ipynb`, `5_ip_creating_deployments.ipynb`, `6_scheduling_materialization_jobs.ipynb` |
| 5 | LLM-enhanced re-ranking *(optional)* | `7_ip_creating_deployments_llm_ranking.ipynb` |

### Running on Google Colab

Copy any notebook into your Google Drive, open with Colab, and run. Each notebook has a setup block at the top that installs dependencies automatically.

## Dataset

The [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset from Kaggle is used throughout. It's open for academic and educational use.

- **105k** fashion articles
- **137k** customers
- **31M** transactions

## Tech Stack

| Layer | Tools |
|-------|-------|
| Feature engineering | Polars |
| Model training | TensorFlow Recommenders, CatBoost |
| Inference | Local artifact store, Streamlit |
| LLM layer | Gemini API |
| UI | Streamlit |
| Orchestration | GitHub Actions, Makefile |

## Acknowledgements

This project was built while following a structured MLOps course on building real-time recommender systems. Hopsworks sponsored the infrastructure side. The original course material can be found on [Decoding ML](https://decodingml.substack.com/p/the-ultimate-recommender-system-framework) if you'd like more context on the design decisions.

## License

MIT — see [LICENSE](LICENSE) for details.
