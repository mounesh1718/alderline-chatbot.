from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Contract(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)


class ChatInput(Contract):
    message: str=Field(min_length=1,max_length=15000)
    session_id: str|None=Field(default=None,pattern=r'^[a-f0-9]{32}$')

    @field_validator('message')
    @classmethod
    def nonblank(cls,value):
        value=value.strip()
        if not value:
            raise ValueError('Please enter a question.')
        return value


class Message(Contract):
    role: Literal['user','assistant']
    content: str=Field(min_length=1,max_length=10000)


class QueryPlan(Contract):
    original_query: str
    search_query: str
    route: Literal['greeting','rag_retrieval','clarification_required','out_of_scope','demo_refund']
    requires_retrieval: bool
    follow_up: bool=False
    immediate_answer: str|None=None
    sku: str|None=None
    subqueries: list[str]=Field(default_factory=list)


class Passage(Contract):
    chunk_id: str=Field(min_length=1)
    text: str=Field(min_length=1)
    document_id: str
    document_name: str
    document_version: str
    generation: str
    page_start: int=Field(ge=1)
    page_end: int=Field(ge=1)
    heading: str|None=None
    subheading: str|None=None
    product_sku: str|None=None
    catalog_product_sku: str|None=None
    content_hash: str
    extraction_method: str
    bm25_rank: int|None=None
    semantic_rank: int|None=None
    bm25_score: float|None=None
    cosine_distance: float|None=None
    rrf_score: float|None=None
    relevance_score: float|None=None
    source_id: str|None=None

    @field_validator('text','document_id','document_name','document_version','generation','content_hash')
    @classmethod
    def usable_source(cls,value):
        if not value.strip():
            raise ValueError('Source text and required metadata must be nonempty.')
        return value

    @model_validator(mode='after')
    def valid_pages(self):
        if self.page_end<self.page_start:
            raise ValueError('Invalid source page range.')
        return self


class RetrievalBatch(Contract):
    search_type: Literal['bm25','semantic','hybrid']
    results: list[Passage]=Field(default_factory=list)
    status: Literal['success','degraded','failed']='success'
    error_code: str|None=None


class Evidence(Contract):
    evidence_status: Literal['sufficient','partial','insufficient','conflicting']
    selected_chunks: list[Passage]
    checks: dict[str,str]=Field(default_factory=dict)


class PromptPacket(Contract):
    user_question: str
    system: str
    contents: str
    counts: dict[str,int]
    evidence: Evidence
    history: list[Message]


class Quote(Contract):
    source_id: str
    quote: str=Field(min_length=1)


class Claim(Contract):
    text: str=Field(min_length=1)
    source_ids: list[str]=Field(min_length=1)
    evidence_quotes: list[Quote]=Field(min_length=1)


class Draft(Contract):
    answer: str=Field(min_length=1,max_length=8000)
    answer_status: Literal['answered','partially_answered','insufficient_evidence','clarification_required','out_of_scope','review_required']
    source_ids: list[str]
    requires_human_review: bool
    claims: list[Claim]


class Verification(Contract):
    supported: bool
    relevant: bool
    conditions_preserved: bool
    reason: str


class ValidationReport(Contract):
    schema_valid: bool=True
    citations_valid: bool=False
    answer_relevant: bool|None=None
    grounding_status: Literal['unknown','quote_checked','model_verified','unsupported']='unknown'
    conditions_preserved: bool|None=None
    truncated: bool=False
    requires_semantic_check: bool=False
    errors: list[str]=Field(default_factory=list)


class ChatOutput(Contract):
    request_id: str
    session_id: str
    status: Literal['success','partially_answered','insufficient_evidence','clarification_required','out_of_scope',
                    'review_required','temporarily_unavailable']
    answer: str


class ExecutionState(Contract):
    request_id: str
    session_ref: str
    status: str
    current_step: str
    steps: dict[str,Literal['pending','processing','success','failed','skipped','degraded']]
    retrieved_chunk_ids: list[str]
    retry_count: int=Field(ge=0)
    elapsed_ms: float=Field(ge=0)
