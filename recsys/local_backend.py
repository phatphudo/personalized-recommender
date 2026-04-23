from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from recsys.config import settings
from recsys.training.two_tower import QueryTower


def _feature_dir() -> Path:
    return settings.LOCAL_ARTIFACTS_DIR / "features"


def _model_dir() -> Path:
    return settings.LOCAL_ARTIFACTS_DIR / "models"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _month_features(transaction_date: str) -> tuple[float, float]:
    month = datetime.fromisoformat(transaction_date).month
    angle = month * (2 * np.pi / 12)
    return float(np.sin(angle)), float(np.cos(angle))


class LocalTrainingFeatureView:
    def __init__(self, df: pd.DataFrame, seed: int = 27) -> None:
        self._df = df.reset_index(drop=True)
        self._seed = seed

    def train_validation_test_split(self, validation_size: float, test_size: float, description: str):
        rng = np.random.default_rng(self._seed)
        indices = rng.permutation(len(self._df))

        test_count = int(len(indices) * test_size)
        val_count = int(len(indices) * validation_size)

        test_idx = indices[:test_count]
        val_idx = indices[test_count : test_count + val_count]
        train_idx = indices[test_count + val_count :]

        train_df = self._df.iloc[train_idx].reset_index(drop=True)
        val_df = self._df.iloc[val_idx].reset_index(drop=True)
        test_df = self._df.iloc[test_idx].reset_index(drop=True)

        return train_df, val_df, test_df, None, None, None


class LocalArticlesFeatureView:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df.copy()
        self._columns = list(self._df.columns)
        self._by_article_id = self._df.set_index("article_id", drop=False)
        self._article_ids = self._df["article_id"].astype(str).tolist()
        self._embedding_matrix = np.vstack(self._df["embeddings"].to_numpy()).astype(
            np.float32
        )
        self._embedding_norms = np.linalg.norm(self._embedding_matrix, axis=1)

    def get_feature_vector(self, key: dict, return_type: str | None = None):
        article_id = str(key["article_id"])
        if article_id not in self._by_article_id.index:
            return None

        row = self.get_feature_row(article_id)
        if row is None:
            return None

        if return_type == "pandas":
            return pd.DataFrame([row])

        return [row[column] for column in self._columns]

    def get_feature_row(self, article_id: str):
        article_id = str(article_id)
        if article_id not in self._by_article_id.index:
            return None

        return self._by_article_id.loc[article_id]

    def find_neighbors(self, embedding, k: int = 25):
        query = np.asarray(embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []

        similarities = (self._embedding_matrix @ query) / (
            self._embedding_norms * query_norm + 1e-12
        )
        top_k = min(k, len(similarities))
        top_indices = np.argpartition(similarities, -top_k)[-top_k:]

        return sorted(
            (
                (self._article_ids[idx], float(similarities[idx]))
                for idx in top_indices
            ),
            key=lambda pair: pair[1],
            reverse=True,
        )


class LocalNoopDeployment:
    def start(self, await_running: int = 0):
        return self

    def stop(self):
        return self


@dataclass
class LocalRecommenderArtifacts:
    customers_df: pd.DataFrame
    articles_df: pd.DataFrame
    transactions_df: pd.DataFrame
    candidate_embeddings_df: pd.DataFrame
    ranking_model: object
    ranking_feature_names: list[str]
    query_model: QueryTower


class LocalRecommenderService:
    def __init__(self, artifacts: LocalRecommenderArtifacts) -> None:
        self._artifacts = artifacts
        self._customer_ages = (
            artifacts.customers_df[["customer_id", "age"]]
            .drop_duplicates(subset=["customer_id"])
            .set_index("customer_id")["age"]
        )
        self._article_features = artifacts.articles_df.set_index("article_id", drop=False)
        self._candidate_ids = artifacts.candidate_embeddings_df["article_id"].tolist()
        self._candidate_matrix = np.vstack(artifacts.candidate_embeddings_df["embeddings"].to_numpy())
        self._purchased_by_customer = (
            artifacts.transactions_df.groupby("customer_id")["article_id"].agg(set).to_dict()
        )

    def record_purchase(self, purchase_data: dict) -> None:
        customer_id = str(purchase_data["customer_id"])
        article_id = str(purchase_data["article_id"])
        self._purchased_by_customer.setdefault(customer_id, set()).add(article_id)

    def predict(self, inputs: list[dict]) -> dict:
        request = inputs[0]
        customer_id = str(request["customer_id"])
        transaction_date = request["transaction_date"]
        if customer_id not in self._customer_ages:
            raise KeyError(f"Unknown customer_id: {customer_id}")

        age = float(self._customer_ages.loc[customer_id])
        month_sin, month_cos = _month_features(transaction_date)

        query_inputs = {
            "customer_id": tf.constant([customer_id]),
            "age": tf.constant([age], dtype=tf.float32),
            "month_sin": tf.constant([month_sin], dtype=tf.float32),
            "month_cos": tf.constant([month_cos], dtype=tf.float32),
        }
        query_embedding = self._artifacts.query_model(query_inputs).numpy()[0]
        scores = self._candidate_matrix @ query_embedding

        top_k = min(settings.LOCAL_CANDIDATE_TOP_K, len(self._candidate_ids))
        candidate_indices = np.argpartition(scores, -top_k)[-top_k:]
        candidate_pairs = sorted(
            ((self._candidate_ids[idx], float(scores[idx])) for idx in candidate_indices),
            key=lambda pair: pair[1],
            reverse=True,
        )

        purchased_items = self._purchased_by_customer.get(customer_id, set())
        candidate_item_ids = [
            article_id for article_id, _ in candidate_pairs if article_id not in purchased_items
        ]

        ranking_inputs = self._build_ranking_inputs(
            customer_id=customer_id,
            age=age,
            month_sin=month_sin,
            month_cos=month_cos,
            article_ids=candidate_item_ids,
        )
        ranking_scores = self._artifacts.ranking_model.predict_proba(ranking_inputs)[:, 1]
        ranking = sorted(
            zip(ranking_scores.tolist(), candidate_item_ids),
            key=lambda pair: pair[0],
            reverse=True,
        )

        return {"predictions": {"ranking": ranking}}

    def _build_ranking_inputs(
        self,
        customer_id: str,
        age: float,
        month_sin: float,
        month_cos: float,
        article_ids: list[str],
    ) -> pd.DataFrame:
        if not article_ids:
            return pd.DataFrame(columns=self._artifacts.ranking_feature_names)

        article_rows = (
            self._article_features.loc[article_ids][
                [
                    "article_id",
                    "product_type_name",
                    "product_group_name",
                    "graphical_appearance_name",
                    "colour_group_name",
                    "perceived_colour_value_name",
                    "perceived_colour_master_name",
                    "department_name",
                    "index_name",
                    "index_group_name",
                    "section_name",
                    "garment_group_name",
                ]
            ]
            .reset_index(drop=True)
        )
        article_rows["customer_id"] = customer_id
        article_rows["age"] = age
        article_rows["month_sin"] = month_sin
        article_rows["month_cos"] = month_cos

        return article_rows[self._artifacts.ranking_feature_names]


def _load_query_model() -> QueryTower:
    metadata = _load_json(_model_dir() / "query_model_metadata.json")
    model = QueryTower(
        user_ids=metadata["user_ids"],
        emb_dim=metadata["embedding_size"],
    )
    model(
        {
            "customer_id": tf.constant([metadata["sample_customer_id"]]),
            "age": tf.constant([metadata["sample_age"]], dtype=tf.float32),
            "month_sin": tf.constant([0.0], dtype=tf.float32),
            "month_cos": tf.constant([1.0], dtype=tf.float32),
        }
    )
    model.load_weights(_model_dir() / "query_model.weights.h5")

    return model


def load_local_artifacts() -> LocalRecommenderArtifacts:
    required_paths = [
        _feature_dir() / "customers.parquet",
        _feature_dir() / "articles.parquet",
        _feature_dir() / "transactions.parquet",
        _feature_dir() / "candidate_embeddings.parquet",
        _model_dir() / "ranking_model.pkl",
        _model_dir() / "ranking_model_metadata.json",
        _model_dir() / "query_model.weights.h5",
        _model_dir() / "query_model_metadata.json",
    ]
    missing_paths = [path for path in required_paths if not path.exists()]
    if missing_paths:
        missing = "\n".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            "Local recommender artifacts are missing. Run `make build-local-artifacts` first.\n"
            f"Missing paths:\n{missing}"
        )

    customers_df = pd.read_parquet(_feature_dir() / "customers.parquet")
    articles_df = pd.read_parquet(_feature_dir() / "articles.parquet")
    transactions_df = pd.read_parquet(_feature_dir() / "transactions.parquet")
    candidate_embeddings_df = pd.read_parquet(_feature_dir() / "candidate_embeddings.parquet")

    ranking_model = joblib.load(_model_dir() / "ranking_model.pkl")
    ranking_metadata = _load_json(_model_dir() / "ranking_model_metadata.json")
    query_model = _load_query_model()

    return LocalRecommenderArtifacts(
        customers_df=customers_df,
        articles_df=articles_df,
        transactions_df=transactions_df,
        candidate_embeddings_df=candidate_embeddings_df,
        ranking_model=ranking_model,
        ranking_feature_names=ranking_metadata["feature_names"],
        query_model=query_model,
    )


def get_local_service() -> LocalRecommenderService:
    if "local_recommender_artifacts" not in st.session_state:
        st.session_state.local_recommender_artifacts = load_local_artifacts()

    if "local_recommender_service" not in st.session_state:
        st.session_state.local_recommender_service = LocalRecommenderService(
            st.session_state.local_recommender_artifacts
        )

    return st.session_state.local_recommender_service


def get_local_deployments():
    if "local_recommender_artifacts" not in st.session_state:
        st.session_state.local_recommender_artifacts = load_local_artifacts()

    artifacts = st.session_state.local_recommender_artifacts
    articles_fv = LocalArticlesFeatureView(artifacts.articles_df)
    ranking_deployment = LocalNoopDeployment()
    query_model_deployment = get_local_service()

    return articles_fv, ranking_deployment, query_model_deployment


def get_local_demo_customer_ids(limit: int = 5) -> list[str]:
    artifacts = load_local_artifacts()
    customer_ids = (
        artifacts.transactions_df["customer_id"]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )

    if len(customer_ids) < limit:
        raise ValueError(
            f"Expected at least {limit} sampled customer IDs, found {len(customer_ids)}."
        )

    return customer_ids[:limit]


def get_local_customer_summary(customer_id: str) -> dict | None:
    artifacts = load_local_artifacts()

    customer_rows = artifacts.customers_df.loc[
        artifacts.customers_df["customer_id"].astype(str) == str(customer_id)
    ]
    if customer_rows.empty:
        return None

    customer_row = customer_rows.iloc[0]
    transactions = artifacts.transactions_df.loc[
        artifacts.transactions_df["customer_id"].astype(str) == str(customer_id)
    ].copy()

    purchase_count = int(len(transactions))
    unique_items = int(transactions["article_id"].astype(str).nunique())
    last_purchase = None
    if not transactions.empty and "t_dat" in transactions.columns:
        last_purchase = pd.to_datetime(
            transactions["t_dat"].max(),
            unit="ms",
            errors="coerce",
        )
        if pd.notna(last_purchase):
            last_purchase = last_purchase.strftime("%Y-%m-%d")
        else:
            last_purchase = None

    return {
        "customer_id": str(customer_row["customer_id"]),
        "age": float(customer_row["age"]) if pd.notna(customer_row["age"]) else None,
        "age_group": customer_row.get("age_group"),
        "club_member_status": customer_row.get("club_member_status"),
        "postal_code": customer_row.get("postal_code"),
        "purchase_count": purchase_count,
        "unique_items": unique_items,
        "last_purchase_date": last_purchase,
    }
