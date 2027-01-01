import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ingestion.upload import replace_pdf


@pytest.mark.parametrize('slot,doc', [('policy', 'alderline-store-policy-handbook'),
                                     ('product', 'alderline-product-catalog-and-care-guide')])
def test_success_cleans_only_selected_slot(tmp_path, monkeypatch, slot, doc):
    import ingestion.upload as upload
    import ingestion.chroma_store as chroma_module
    import ingestion.elasticsearch_store as elastic_module
    chroma = MagicMock()
    elastic = MagicMock()
    elastic.client.delete_by_query.return_value = {'failures': [], 'version_conflicts': 0}
    monkeypatch.setattr(upload, 'process', lambda paths, settings: [{
        'status': 'indexed', 'document_id': doc, 'generation': 'new',
        'embedding_revision': 'revision', 'total_pages': 1, 'chunks': 1,
        'manual_review_required': False}])
    monkeypatch.setattr(chroma_module, 'ChromaStore', lambda *args: chroma)
    monkeypatch.setattr(elastic_module, 'ElasticsearchStore', lambda *args: elastic)
    import pymupdf
    with pymupdf.open() as pdf:
        pdf.new_page()
        content = pdf.tobytes()
    result = replace_pdf(slot, content, SimpleNamespace(data_dir=tmp_path, index='test'))
    assert result['cleanup'] == 'complete'
    condition = chroma.collection.delete.call_args.kwargs['where']['$and']
    assert condition == [{'document_id': {'$eq': doc}}, {'generation': {'$ne': 'new'}}]
    assert elastic.client.delete_by_query.call_args.kwargs['query']['bool']['filter'] == [{'term': {'document_id': doc}}]


def test_failed_processing_does_not_delete_previous_data(tmp_path, monkeypatch):
    import ingestion.upload as upload
    import ingestion.chroma_store as chroma_module
    chroma = MagicMock()
    monkeypatch.setattr(chroma_module, 'ChromaStore', lambda *args: chroma)
    monkeypatch.setattr(upload, 'process', lambda *args: [{'status': 'failed', 'error': 'bad PDF'}])
    import pymupdf
    with pymupdf.open() as pdf:
        pdf.new_page()
        content = pdf.tobytes()
    with pytest.raises(RuntimeError, match='previous document remains active'):
        replace_pdf('policy', content, SimpleNamespace(data_dir=tmp_path))
    chroma.collection.delete.assert_not_called()


def test_cleanup_failure_is_reported_after_success(tmp_path, monkeypatch):
    import pymupdf
    import ingestion.upload as upload
    import ingestion.chroma_store as chroma_module
    import ingestion.elasticsearch_store as elastic_module
    chroma = MagicMock()
    chroma.collection.delete.side_effect = OSError('unavailable')
    elastic = MagicMock()
    monkeypatch.setattr(upload, 'process', lambda *args: [{'status': 'indexed',
        'document_id': 'alderline-store-policy-handbook', 'generation': 'new',
        'embedding_revision': 'revision', 'total_pages': 1, 'chunks': 1, 'manual_review_required': False}])
    monkeypatch.setattr(chroma_module, 'ChromaStore', lambda *args: chroma)
    monkeypatch.setattr(elastic_module, 'ElasticsearchStore', lambda *args: elastic)
    with pymupdf.open() as pdf:
        pdf.new_page()
        result = replace_pdf('policy', pdf.tobytes(), SimpleNamespace(data_dir=tmp_path, index='test'))
    assert result['cleanup'] == 'pending'
    elastic.close.assert_called_once()


def test_invalid_pdf_rejected_before_processing(tmp_path):
    with pytest.raises(ValueError, match='valid PDF'):
        replace_pdf('policy', b'not a PDF', SimpleNamespace(data_dir=tmp_path))


def test_upload_endpoint_checks_origin_type_and_slot(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from rag.api import router
    import ingestion.upload as upload
    app = FastAPI()
    app.include_router(router)
    monkeypatch.setattr(upload, 'replace_pdf', lambda slot, data: {'slot': slot, 'cleanup': 'complete'})
    client = TestClient(app, client=('127.0.0.1', 1234))
    headers = {'origin': 'http://localhost:5173', 'content-type': 'application/pdf'}
    assert client.post('/api/documents/product', headers=headers, content=b'%PDF-test').json()['slot'] == 'product'
    assert client.post('/api/documents/product', headers={**headers, 'origin': 'https://example.com'}, content=b'%PDF-test').status_code == 403
    assert client.post('/api/documents/unknown', headers=headers, content=b'%PDF-test').status_code == 404
    assert client.post('/api/documents/policy', headers=headers, content=b'bad').status_code == 400


@pytest.mark.skipif(os.getenv('RUN_INGESTION_INTEGRATION') != '1', reason='Requires local Elasticsearch and model')
def test_real_slot_replacement_and_failed_upload(settings):
    import pymupdf
    from ingestion.chroma_store import ChromaStore
    from ingestion.elasticsearch_store import ElasticsearchStore

    settings.es_url = os.getenv('ELASTICSEARCH_URL', 'http://127.0.0.1:9201')
    settings.index = 'alderline-upload-test-' + __import__('uuid').uuid4().hex[:12]
    def pdf(sentence):
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((40, 80), sentence, fontsize=11)
            return document.tobytes()
    policy = replace_pdf('policy', pdf('Eligible orders have fourteen days for a standard return.'), settings)
    product = replace_pdf('product', pdf('Product desk lamp has a brass finish and replaceable shade.'), settings)
    assert policy['cleanup'] == product['cleanup'] == 'complete'
    again = replace_pdf('product', pdf('Product desk lamp has a silver finish and replaceable shade.'), settings)
    assert again['cleanup'] == 'complete'
    import json
    manifests = settings.data_dir / 'active_documents'
    p = json.loads((manifests / 'alderline-store-policy-handbook.json').read_text())
    q = json.loads((manifests / 'alderline-product-catalog-and-care-guide.json').read_text())
    chroma = ChromaStore(settings, q['embedding_revision'])
    elastic = ElasticsearchStore(settings, q['embedding_revision'])
    try:
        assert set(chroma.collection.get()['ids']) == set(p['chunk_ids'] + q['chunk_ids'])
        assert elastic.client.count(index=settings.index)['count'] == len(p['chunk_ids']) + len(q['chunk_ids'])
        with pytest.raises(ValueError):
            replace_pdf('product', b'%PDF-invalid', settings)
        assert json.loads((manifests / 'alderline-product-catalog-and-care-guide.json').read_text()) == q
    finally:
        elastic.close()
