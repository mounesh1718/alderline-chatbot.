import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator,ConfigDict

BACKEND=Path(__file__).resolve().parents[1]
load_dotenv(BACKEND/'.env')


class Settings(BaseModel):
    model_config=ConfigDict(hide_input_in_errors=True)
    data_dir: Path=BACKEND/'data'
    chroma_directory: Path=BACKEND/'data/chroma_db'
    collection: str='alderline_documents'
    index: str='alderline_chunks'
    es_url: str='http://127.0.0.1:9201'
    es_api_key: str|None=Field(default=None,repr=False)
    es_ca_certs: str|None=None
    redis_url: str='redis://127.0.0.1:6379/0'
    redis_timeout_seconds: float=3
    embedding_model: str='BAAI/bge-small-en-v1.5'
    reranker_model: str='cross-encoder/ms-marco-MiniLM-L6-v2'
    gemini_model: str='gemini-3.5-flash-lite'
    gemini_api_key: str|None=Field(default=None,repr=False)
    bm25_top_k: int=Field(default=20,ge=1,le=100)
    semantic_top_k: int=Field(default=20,ge=1,le=100)
    rrf_constant: int=Field(default=60,ge=1)
    rrf_top_k: int=Field(default=15,ge=1,le=100)
    final_top_k: int=Field(default=4,ge=1,le=8)
    rerank_min_score: float|None=None  # Calibrate with the evaluation runner.
    max_input_tokens: int=3500
    max_output_tokens: int=Field(default=500,ge=1,le=500)
    user_input_target_tokens: int=200
    max_user_tokens: int=1500
    max_history_tokens: int=500
    max_context_tokens: int=2000
    max_system_tokens: int=750
    max_metadata_tokens: int=300
    max_history_turns: int=5
    request_state_ttl: int=1800
    session_history_ttl: int=86400
    retrieval_cache_ttl: int=600
    max_retries: int=Field(default=2,ge=0,le=2)
    max_regeneration_attempts: int=Field(default=1,ge=0,le=1)
    search_timeout_seconds: float=5
    gemini_timeout_seconds: float=20
    total_request_timeout_seconds: float=30
    model_concurrency: int=Field(default=1,ge=1,le=4)
    rate_limit_per_minute: int=20
    human_review_enabled: bool=False
    semantic_verification: bool=True
    allowed_origins: list[str]=['http://localhost:5173','http://127.0.0.1:5173','http://testserver']
    public_documents: list[str]=['alderline-store-policy-handbook','alderline-product-catalog-and-care-guide']

    @model_validator(mode='after')
    def validate_config(self):
        if self.human_review_enabled:
            raise ValueError('Human review requires a durable review repository and authorized reviewer UI; this feature remains disabled.')
        for name in ['max_input_tokens','max_output_tokens','user_input_target_tokens','max_user_tokens','max_history_tokens','max_context_tokens',
                     'max_system_tokens','max_metadata_tokens','max_history_turns','request_state_ttl','session_history_ttl',
                     'retrieval_cache_ttl','rate_limit_per_minute','redis_timeout_seconds','search_timeout_seconds','gemini_timeout_seconds','total_request_timeout_seconds']:
            if getattr(self,name)<=0:
                raise ValueError(f'{name} must be positive.')
        if self.user_input_target_tokens > self.max_user_tokens:
            raise ValueError('User input target cannot exceed its hard limit.')
        return self

    @classmethod
    def from_env(cls):
        aliases={'data_dir':'INGESTION_DATA_DIR','chroma_directory':'CHROMA_PERSIST_DIRECTORY','collection':'CHROMA_COLLECTION',
                 'index':'ELASTICSEARCH_INDEX','es_url':'ELASTICSEARCH_URL','es_api_key':'ELASTICSEARCH_API_KEY',
                 'es_ca_certs':'ELASTICSEARCH_CA_CERTS','gemini_model':'GEMINI_MODEL','gemini_api_key':'GEMINI_API_KEY',
                 'embedding_model':'EMBEDDING_MODEL','reranker_model':'RERANKER_MODEL',
                 'max_user_tokens':'MAX_USER_INPUT_TOKENS','user_input_target_tokens':'USER_INPUT_TARGET_TOKENS'}
        values={}
        for field in cls.model_fields:
            value=os.getenv(aliases.get(field,field.upper()))
            if value:
                if field in ['public_documents','allowed_origins']:
                    value=value.split(',')
                values[field]=value
        result=cls(**values)
        if 'chroma_directory' not in values:
            result.chroma_directory=result.data_dir/'chroma_db'
        return result
