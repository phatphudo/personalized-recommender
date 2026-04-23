install-python:
	uv python install

install:
	uv venv
	. .venv/bin/activate
	uv pip install --all-extras --requirement pyproject.toml

build-local-artifacts:
	uv run python tools/build_local_artifacts.py

start-ui:
	RANKING_MODEL_TYPE=ranking uv run python -m streamlit run streamlit_app.py

start-ui-llm-ranking:
	RANKING_MODEL_TYPE=llmranking uv run python -m streamlit run streamlit_app.py

clean-hopsworks-resources:
	uv run python tools/clean_hopsworks_resources.py

all: feature-engineering train-retrieval train-ranking create-embeddings create-deployments schedule-materialization-jobs

all-local: build-local-artifacts start-ui

feature-engineering:
	uv run ipython notebooks/1_fp_computing_features.ipynb

train-retrieval:
	uv run ipython notebooks/2_tp_training_retrieval_model.ipynb

train-ranking:
	uv run ipython notebooks/3_tp_training_ranking_model.ipynb

create-embeddings:
	uv run ipython notebooks/4_ip_computing_item_embeddings.ipynb

create-deployments:
	uv run ipython notebooks/5_ip_creating_deployments.ipynb

schedule-materialization-jobs:
	uv run ipython notebooks/6_scheduling_materialization_jobs.ipynb

create-deployments-llm-ranking:
	uv run ipython notebooks/7_ip_creating_deployments_llm_ranking.ipynb
