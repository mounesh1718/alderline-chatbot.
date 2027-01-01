"""Opt-in real BGE + Elasticsearch tests; no network service is mocked."""
import json
import os
from pathlib import Path

import pymupdf
import pytest

from ingestion.chroma_store import ChromaStore
from ingestion.elasticsearch_store import ElasticsearchStore
from ingestion.ingestion_pipeline import process
from ingestion.schemas import digest

pytestmark=pytest.mark.skipif(os.getenv('RUN_INGESTION_INTEGRATION')!='1',reason='Set RUN_INGESTION_INTEGRATION=1 with Elasticsearch running.')


def test_real_embedding_index_idempotency_and_partial_failure_recovery(settings,tmp_path,monkeypatch):
    settings.es_url=os.getenv('ELASTICSEARCH_URL','http://localhost:9200')
    settings.index='alderline-test-'+digest(str(tmp_path))[:12]
    path=tmp_path/'policy.pdf'
    with pymupdf.open() as pdf:
        page=pdf.new_page()
        page.insert_text((40,80),'RET-01',fontsize=10)
        page.insert_text((40,110),'Return deadlines',fontsize=20,fontname='hebo')
        page.insert_text((40,150),'Return eligible merchandise within 14 calendar days. SKU FUR-ST32.',fontsize=11)
        pdf.save(path)
    original=ElasticsearchStore.upsert
    def unavailable(*args,**kwargs):
        raise ConnectionError('Simulated transport interruption after Chroma commit')
    monkeypatch.setattr(ElasticsearchStore,'upsert',unavailable)
    first=process([path],settings)[0]
    assert first['status']=='failed'
    assert not (settings.data_dir/'active_documents').exists()
    monkeypatch.setattr(ElasticsearchStore,'upsert',original)
    second=process([path],settings)[0]
    assert second['status']=='indexed'
    assert second['embeddings_generated']==0  # Recovery reuses the real embedding cache.
    third=process([path],settings)[0]
    assert third['status']=='indexed' and third['skipped_unchanged']
    assert third['embeddings_generated']==0
    assert third['chroma_records']==third['elasticsearch_records']==1
    assert third['keyword_smoke_ids'] and third['vector_smoke_ids']
