from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import polars as pl
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recsys.config import settings
from recsys.features.articles import (
    build_embedding_model,
    compute_features_articles,
    generate_embeddings_for_dataframe,
)
from recsys.features.customers import DatasetSampler, compute_features_customers
from recsys.features.interaction import generate_interaction_data
from recsys.features.ranking import compute_ranking_dataset_from_frames
from recsys.features.transactions import compute_features_transactions
from recsys.local_backend import LocalTrainingFeatureView
from recsys.raw_data_sources.h_and_m import (
    extract_articles_df,
    extract_customers_df,
    extract_transactions_df,
)
from recsys.training.ranking import RankingModelFactory, RankingModelTrainer
from recsys.training.two_tower import (
    ItemTowerFactory,
    QueryTowerFactory,
    TwoTowerDataset,
    TwoTowerFactory,
    TwoTowerTrainer,
)


def _feature_dir() -> Path:
    return settings.LOCAL_ARTIFACTS_DIR / "features"


def _model_dir() -> Path:
    return settings.LOCAL_ARTIFACTS_DIR / "models"


def _ensure_dirs() -> None:
    _feature_dir().mkdir(parents=True, exist_ok=True)
    _model_dir().mkdir(parents=True, exist_ok=True)


def _save_parquet(df: pl.DataFrame, path: Path) -> None:
    df.write_parquet(path)


def _build_feature_frames(force_embeddings: bool) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    customers_raw = extract_customers_df()
    transactions_raw = extract_transactions_df()
    articles_raw = extract_articles_df()

    sampled = DatasetSampler(settings.CUSTOMER_DATA_SIZE).sample(
        customers_raw, transactions_raw
    )

    customers_df = compute_features_customers(sampled["customers"])
    valid_customer_ids = customers_df.select("customer_id")
    transactions_df = compute_features_transactions(
        sampled["transactions"].join(valid_customer_ids, on="customer_id", how="inner")
    )

    articles_parquet = _feature_dir() / "articles.parquet"
    if articles_parquet.exists() and not force_embeddings:
        articles_df = pl.read_parquet(articles_parquet)
    else:
        articles_df = compute_features_articles(articles_raw)
        encoder = build_embedding_model(settings.FEATURES_EMBEDDING_MODEL_ID)
        articles_df = generate_embeddings_for_dataframe(
            articles_df,
            text_column="article_description",
            model=encoder,
        )

    interactions_df = generate_interaction_data(transactions_df)
    ranking_df = compute_ranking_dataset_from_frames(
        trans_df=transactions_df,
        articles_df=articles_df,
        customers_df=customers_df,
    )

    return customers_df, articles_df, transactions_df, interactions_df, ranking_df


def _build_retrieval_frame(
    customers_df: pl.DataFrame,
    articles_df: pl.DataFrame,
    transactions_df: pl.DataFrame,
) -> pd.DataFrame:
    return (
        transactions_df.select(
            ["customer_id", "article_id", "t_dat", "price", "month_sin", "month_cos"]
        )
        .join(
            customers_df.select(["customer_id", "age", "club_member_status", "age_group"]),
            on="customer_id",
        )
        .join(
            articles_df.select(["article_id", "garment_group_name", "index_group_name"]),
            on="article_id",
        )
        .to_pandas()
    )


def _train_two_tower(retrieval_df: pd.DataFrame):
    feature_view = LocalTrainingFeatureView(retrieval_df)
    dataset = TwoTowerDataset(feature_view, batch_size=settings.TWO_TOWER_MODEL_BATCH_SIZE)
    train_ds, val_ds = dataset.get_train_val_split()

    query_model = QueryTowerFactory(dataset).build()
    item_model = ItemTowerFactory(dataset).build()
    model = TwoTowerFactory(dataset).build(query_model=query_model, item_model=item_model)
    trainer = TwoTowerTrainer(dataset, model)
    trainer.train(train_ds, val_ds)

    return dataset, query_model, item_model


def _save_query_model(query_model, dataset: TwoTowerDataset) -> None:
    metadata = {
        "user_ids": dataset.properties["user_ids"],
        "embedding_size": settings.TWO_TOWER_MODEL_EMBEDDING_SIZE,
        "sample_customer_id": dataset.properties["user_ids"][0],
        "sample_age": float(dataset.properties["train_df"]["age"].iloc[0]),
    }
    query_model.save_weights(_model_dir() / "query_model.weights.h5")
    (_model_dir() / "query_model_metadata.json").write_text(json.dumps(metadata, indent=2))


def _save_candidate_embeddings(item_model, dataset: TwoTowerDataset, articles_df: pl.DataFrame) -> None:
    candidate_articles_df = (
        articles_df.filter(pl.col("article_id").is_in(dataset.properties["item_ids"]))
        .select(["article_id", "garment_group_name", "index_group_name"])
        .unique(subset=["article_id"])
        .sort("article_id")
    )
    inputs = {
        "article_id": tf.constant(candidate_articles_df["article_id"].to_list()),
        "garment_group_name": tf.constant(candidate_articles_df["garment_group_name"].to_list()),
        "index_group_name": tf.constant(candidate_articles_df["index_group_name"].to_list()),
    }
    embeddings = item_model(inputs).numpy().tolist()
    candidate_embeddings_df = candidate_articles_df.with_columns(
        pl.Series("embeddings", embeddings)
    )
    candidate_embeddings_df.write_parquet(_feature_dir() / "candidate_embeddings.parquet")


def _train_ranking_model(ranking_df: pl.DataFrame) -> None:
    ranking_pd = ranking_df.to_pandas()
    ranking_pd = ranking_pd.sample(frac=1.0, random_state=27).reset_index(drop=True)

    split_idx = int(len(ranking_pd) * (1 - settings.RANKING_DATASET_VALIDATON_SPLIT_SIZE))
    train_df = ranking_pd.iloc[:split_idx].reset_index(drop=True)
    val_df = ranking_pd.iloc[split_idx:].reset_index(drop=True)

    feature_names = [column for column in ranking_pd.columns if column != "label"]
    X_train = train_df[feature_names]
    y_train = train_df["label"]
    X_val = val_df[feature_names]
    y_val = val_df["label"]

    trainer = RankingModelTrainer(
        RankingModelFactory.build(),
        train_dataset=(X_train, y_train),
        eval_dataset=(X_val, y_val),
    )
    model = trainer.fit()

    joblib.dump(model, _model_dir() / "ranking_model.pkl")
    (_model_dir() / "ranking_model_metadata.json").write_text(
        json.dumps({"feature_names": feature_names}, indent=2)
    )


def build_local_artifacts(force_embeddings: bool = False) -> None:
    _ensure_dirs()
    customers_df, articles_df, transactions_df, interactions_df, ranking_df = _build_feature_frames(
        force_embeddings=force_embeddings
    )

    _save_parquet(customers_df, _feature_dir() / "customers.parquet")
    _save_parquet(articles_df, _feature_dir() / "articles.parquet")
    _save_parquet(transactions_df, _feature_dir() / "transactions.parquet")
    _save_parquet(interactions_df, _feature_dir() / "interactions.parquet")
    _save_parquet(ranking_df, _feature_dir() / "ranking.parquet")

    retrieval_df = _build_retrieval_frame(customers_df, articles_df, transactions_df)
    dataset, query_model, item_model = _train_two_tower(retrieval_df)
    _save_query_model(query_model, dataset)
    _save_candidate_embeddings(item_model, dataset, articles_df)
    _train_ranking_model(ranking_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local recommender artifacts.")
    parser.add_argument(
        "--force-embeddings",
        action="store_true",
        help="Recompute article text embeddings even if cached parquet artifacts exist.",
    )
    args = parser.parse_args()

    build_local_artifacts(force_embeddings=args.force_embeddings)


if __name__ == "__main__":
    main()
