from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class CustomerDatasetSize(Enum):
    LARGE = "LARGE"
    MEDIUM = "MEDIUM"
    SMALL = "SMALL"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    RECSYS_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
    LOCAL_ARTIFACTS_DIR: Path = ARTIFACTS_DIR / "local"

    # Hopsworks
    HOPSWORKS_API_KEY: SecretStr | None = None

    # Gemini
    GEMINI_MODEL_ID: str = "gemini-2.5-flash"
    GEMINI_API_KEY: SecretStr | None = None
    LLM_PROVIDER: Literal["gemini", "openai"] = "gemini"
    OPENAI_MODEL_ID: str = "gpt-4o-mini"
    OPENAI_API_KEY: SecretStr | None = None

    # Feature engineering
    CUSTOMER_DATA_SIZE: CustomerDatasetSize = CustomerDatasetSize.SMALL
    FEATURES_EMBEDDING_MODEL_ID: str = "all-MiniLM-L6-v2"

    # Training
    TWO_TOWER_MODEL_EMBEDDING_SIZE: int = 16
    TWO_TOWER_MODEL_BATCH_SIZE: int = 2048
    TWO_TOWER_NUM_EPOCHS: int = 10
    TWO_TOWER_WEIGHT_DECAY: float = 0.001
    TWO_TOWER_LEARNING_RATE: float = 0.01
    TWO_TOWER_DATASET_VALIDATON_SPLIT_SIZE: float = 0.1
    TWO_TOWER_DATASET_TEST_SPLIT_SIZE: float = 0.1

    RANKING_DATASET_VALIDATON_SPLIT_SIZE: float = 0.1
    RANKING_LEARNING_RATE: float = 0.2
    RANKING_ITERATIONS: int = 100
    RANKING_SCALE_POS_WEIGHT: int = 10
    RANKING_EARLY_STOPPING_ROUNDS: int = 5

    # Inference
    RECSYS_BACKEND: Literal["local", "hopsworks"] = "local"
    LOCAL_CANDIDATE_TOP_K: int = 100
    RANKING_MODEL_TYPE: Literal["ranking", "llmranking"] = "ranking"
    CUSTOM_HOPSWORKS_INFERENCE_ENV: str = "custom_env_name"


settings = Settings()
