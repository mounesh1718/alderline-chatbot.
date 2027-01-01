"""Local-only, independently replaceable policy and product PDF slots."""
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from config.ingestion_config import Settings
from ingestion.ingestion_pipeline import exclusive_run, process

log = logging.getLogger('alderline.rag')
SLOTS = {
    'policy': ('Alderline_Store_Policy_Handbook.pdf', 'alderline-store-policy-handbook'),
    'product': ('Alderline_Product_Catalog_and_Care_Guide.pdf', 'alderline-product-catalog-and-care-guide'),
}


def replace_pdf(slot, content, settings=None):
    if slot not in SLOTS:
        raise ValueError('Unknown document type.')
    if not content.startswith(b'%PDF-'):
        raise ValueError('Please select a valid PDF file.')
    import pymupdf
    try:
        with pymupdf.open(stream=content, filetype='pdf') as document:
            if document.needs_pass or not len(document):
                raise ValueError('PDF must contain pages and must not be password protected.')
    except ValueError:
        raise
    except Exception as error:
        raise ValueError('Please select a valid PDF file.') from error
    settings = settings or Settings.from_env()
    filename, document_id = SLOTS[slot]
    # The stable filename gives each slot a stable document identity, regardless
    # of the name chosen by the user for the uploaded file.
    staging = settings.data_dir / 'upload_staging'
    staging.mkdir(parents=True, exist_ok=True)
    with exclusive_run(settings.data_dir):
        with TemporaryDirectory(dir=staging) as temp:
            path = Path(temp) / filename
            path.write_bytes(content)
            log.info('Starting PDF replacement for slot %s', slot)
            report = process([path], settings)[0]
            if report['status'] not in ('indexed', 'indexed_needs_review'):
                log.error('PDF replacement failed for slot %s: %s', slot, report.get('error'))
                raise RuntimeError('The PDF could not be processed. The previous document remains active.')
            if report['document_id'] != document_id:
                raise RuntimeError('Unexpected document identity.')
            # Promotion is already complete. Clean only this slot's old records;
            # cleanup failure must never roll back the newly verified generation.
            from ingestion.chroma_store import ChromaStore
            from ingestion.elasticsearch_store import ElasticsearchStore
            cleanup = 'complete'
            elastic = None
            try:
                chroma = ChromaStore(settings, report['embedding_revision'])
                elastic = ElasticsearchStore(settings, report['embedding_revision'])
                condition = {'$and': [{'document_id': {'$eq': document_id}},
                                      {'generation': {'$ne': report['generation']}}]}
                chroma.collection.delete(where=condition)
                result = elastic.client.delete_by_query(index=settings.index, refresh=True,
                    query={'bool': {'filter': [{'term': {'document_id': document_id}}],
                                    'must_not': [{'term': {'generation': report['generation']}}]}},
                    conflicts='proceed')
                if result.get('failures') or result.get('version_conflicts'):
                    raise RuntimeError('Some old search records could not be removed.')
            except Exception:
                cleanup = 'pending'
                log.exception('Old-record cleanup failed for slot %s', slot)
            finally:
                if elastic:
                    elastic.close()
            log.info('PDF replacement finished for slot %s; cleanup=%s', slot, cleanup)
            return {'slot': slot, 'status': report['status'], 'pages': report['total_pages'],
                    'chunks': report['chunks'], 'cleanup': cleanup,
                    'review_required': report['manual_review_required']}
