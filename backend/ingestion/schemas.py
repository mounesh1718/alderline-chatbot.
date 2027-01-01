"""Validated, traceable local artifact contracts."""
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Block(StrictModel):
    block_id: str
    block_type: Literal['heading', 'paragraph', 'table', 'list', 'caption']
    heading: str | None = None
    subheading: str | None = None
    text: str = Field(min_length=1)
    reading_order: int = Field(ge=1)
    bounding_box: list[float] = Field(min_length=4, max_length=4)
    columns: list[str] | None = None
    rows: list[list[str]] | None = None
    ocr_confidence: float | None = None
    warnings: list[str] = Field(default_factory=list)
    excluded_as_layout: bool = False


class Page(StrictModel):
    page_number: int = Field(ge=1)
    extraction_method: Literal['native', 'ocr', 'hybrid']
    ocr_confidence: float | None = None
    blocks: list[Block]
    warnings: list[str] = Field(default_factory=list)


class Document(StrictModel):
    document_id: str
    document_name: str
    document_type: str
    document_version: str | None = None
    file_hash: str
    processing_version: str = '1'
    total_pages: int = Field(ge=1)
    pages: list[Page]

    @model_validator(mode='after')
    def validate_pages(self):
        if [p.page_number for p in self.pages] != list(range(1, self.total_pages + 1)):
            raise ValueError('Every PDF page must occur once, in source order.')
        ids = [b.block_id for p in self.pages for b in p.blocks]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate source block IDs.')
        return self


class Chunk(StrictModel):
    chunk_id: str
    document_id: str
    document_name: str
    document_type: str
    document_version: str | None
    heading: str | None
    subheading: str | None
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    source_block_ids: list[str] = Field(min_length=1)
    chunk_type: str
    chunk_index: int = Field(ge=1)
    chunk_text: str = Field(min_length=1)
    embedding_text: str = Field(min_length=1)
    token_count: int = Field(ge=1, le=500)
    overlap_tokens: int = Field(ge=0, le=70)
    extraction_method: str
    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None
    content_hash: str
    product_sku: str | None = None

    @model_validator(mode='after')
    def valid_pages(self):
        if self.page_end < self.page_start:
            raise ValueError('Invalid page range.')
        return self


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
