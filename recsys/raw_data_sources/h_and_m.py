import polars as pl

from recsys.config import settings


def extract_articles_df() -> pl.DataFrame:
    return pl.read_csv(
        settings.DATA_DIR / "articles.csv",
        try_parse_dates=True,
    )


def extract_customers_df() -> pl.DataFrame:
    return pl.read_csv(
        settings.DATA_DIR / "customers.csv",
        try_parse_dates=True,
    )


def extract_transactions_df() -> pl.DataFrame:
    return pl.read_csv(
        settings.DATA_DIR / "transactions_train.csv",
        try_parse_dates=True,
    )
