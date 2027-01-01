import math

import pytest

from conftest import make_document
from ingestion.chunk_documents import Chunker
from ingestion.chroma_store import ChromaStore
from ingestion.elasticsearch_store import MAPPINGS


def test_chroma_persistence_upsert_metadata(tokenizer,settings):
    chunks=Chunker(tokenizer,settings).chunk(make_document('Return eligible items within 14 calendar days.'))
    vector=[1/math.sqrt(384)]*384
    store=ChromaStore(settings,'test-revision')
    store.upsert(chunks,[vector],'test-generation')
    store.upsert(chunks,[vector],'test-generation')
    reopened=ChromaStore(settings,'test-revision')
    assert reopened.verify(chunks,'test-generation')=={c.chunk_id for c in chunks}
    assert reopened.collection.count()==1
    assert reopened.collection.query(query_embeddings=[vector],n_results=1)['ids'][0]==[chunks[0].chunk_id]


def test_reject_incompatible_chroma(settings):
    ChromaStore(settings,'first')
    with pytest.raises(ValueError,match='different model'):
        ChromaStore(settings,'other')


def test_explicit_elasticsearch_mappings():
    assert MAPPINGS['dynamic']=='strict'
    assert MAPPINGS['properties']['chunk_id']['type']=='keyword'
    assert MAPPINGS['properties']['chunk_text']['similarity']=='BM25'
    assert MAPPINGS['properties']['page_start']['type']=='integer'
