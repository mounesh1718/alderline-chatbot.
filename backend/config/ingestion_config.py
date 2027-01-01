"""Ingestion settings; intentionally independent of the chat configuration."""
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

BACKEND = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND / '.env')


class Settings(BaseModel):
    data_dir: Path = BACKEND / 'data'
    model: str = 'BAAI/bge-small-en-v1.5'
    revision: str = 'main'
    chunk_size: int = Field(default=500, ge=32, le=500)
    overlap: int = Field(default=70, ge=0)
    batch_size: int = Field(default=32, ge=1)
    dpi: int = Field(default=300, ge=150)
    ocr_confidence: float = Field(default=80, ge=0, le=100)
    ocr_language: str = 'eng'
    tesseract_cmd: str | None = None
    es_url: str = 'http://localhost:9200'
    es_api_key: str | None = None
    es_ca_certs: str | None = None
    collection: str = 'alderline_documents'
    index: str = 'alderline_chunks'
    retries: int = Field(default=2, ge=0, le=5)
    timeout: int = Field(default=30, ge=1)

    @model_validator(mode='after')
    def valid_overlap(self):
        if self.overlap >= self.chunk_size:
            raise ValueError('Overlap must be smaller than chunk_size.')
        return self

    @classmethod
    def from_env(cls):
        mapping = {'data_dir': 'INGESTION_DATA_DIR', 'revision': 'INGESTION_MODEL_REVISION',
                   'batch_size': 'INGESTION_BATCH_SIZE', 'tesseract_cmd': 'TESSERACT_CMD',
                   'es_url': 'ELASTICSEARCH_URL', 'es_api_key': 'ELASTICSEARCH_API_KEY',
                   'es_ca_certs': 'ELASTICSEARCH_CA_CERTS'}
        return cls(**{key: os.environ[name] for key, name in mapping.items() if os.getenv(name)})
