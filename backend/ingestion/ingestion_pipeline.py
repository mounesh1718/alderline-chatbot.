"""CLI: python -m ingestion.ingestion_pipeline <PDF> [<PDF> ...]."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import statistics
import sys
import time

from config.ingestion_config import Settings
from ingestion.extract_pdf import extract_document, extraction_recipe
from ingestion.schemas import Document, atomic_json, digest

log=logging.getLogger('ingestion')
PIPELINE_VERSION='1'


class JsonFormatter(logging.Formatter):
    def format(self,record):
        value={'timestamp':self.formatTime(record),'level':record.levelname,
               'logger':record.name,'message':record.getMessage()}
        if record.exc_info:
            value['exception']=self.formatException(record.exc_info)
        return json.dumps(value,ensure_ascii=False)


@contextmanager
def exclusive_run(directory):
    directory.mkdir(parents=True,exist_ok=True)
    lock=directory/'.ingestion.lock'
    try:
        handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError('Another ingestion is running, or a crashed run left data/.ingestion.lock. Confirm no ingestion is running before removing that lock.') from error
    try:
        os.write(handle,str(os.getpid()).encode())
        os.close(handle)
        yield
    finally:
        lock.unlink(missing_ok=True)


def process(paths,settings,stage='index'):
    results=[]
    service,chroma,elastic=None,None,None
    try:
        for path in paths:
            report={'document_name':path.name,'status':'started','stage':stage}
            promotion=None
            state_path=settings.data_dir/'manifests'/(digest(str(path.resolve()))[:24]+'.json')
            previous=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
            try:
                if not path.is_file():
                    raise FileNotFoundError(f'PDF not found: {path}')
                file_hash=hashlib.sha256(path.read_bytes()).hexdigest()
                recipe=extraction_recipe(settings)
                artifact=settings.data_dir/'extracted'/f'{path.stem}_{file_hash[:16]}_{recipe}.json'
                if artifact.exists():
                    document=Document.model_validate(json.loads(artifact.read_text(encoding='utf-8')))
                    if document.file_hash!=file_hash:
                        raise ValueError('Cached extraction hash mismatch.')
                else:
                    document=extract_document(path,settings)
                    atomic_json(artifact,document.model_dump())
                warnings=[f'Page {page.page_number}: {message}' for page in document.pages for message in page.warnings]
                warnings += [f'Page {p.page_number} {b.block_id}: {message}' for p in document.pages for b in p.blocks for message in b.warnings]
                from ingestion.quality_check import check_extraction
                quality=check_extraction(path,document)
                for page in quality['pages']:
                    if page['status']!='checked':
                        warnings.append(f"Page {page['page']}: extraction requires review ({page['status']}).")
                report.update(document_id=document.document_id,file_hash=file_hash,total_pages=document.total_pages,
                    ocr_pages=sum(p.extraction_method!='native' for p in document.pages),
                    tables=sum(b.block_type=='table' for p in document.pages for b in p.blocks),
                    extraction_path=str(artifact),warnings=warnings,extraction_quality=quality)
                if any(not p.blocks for p in document.pages):
                    raise ValueError('Extraction contains empty pages; manual review required.')
                if stage=='extract':
                    report['status']='extracted_needs_review' if warnings else 'extracted'
                else:
                    from ingestion.chunk_documents import Chunker, write_chunks
                    from ingestion.embedding_service import EmbeddingService
                    if service is None:
                        service=EmbeddingService(settings)
                    chunks=Chunker(service.tokenizer,settings).chunk(document)
                    chunk_recipe=digest(''.join(c.chunk_id for c in chunks))[:12]
                    chunk_path=settings.data_dir/'chunks'/f'{document.document_id}_{file_hash[:16]}_{chunk_recipe}.jsonl'
                    write_chunks(chunk_path,chunks)
                    counts=[c.token_count for c in chunks]
                    report.update(chunks=len(chunks),chunk_path=str(chunk_path),token_min=min(counts),token_max=max(counts),
                                  token_average=statistics.mean(counts),embedding_model=settings.model,embedding_revision=service.revision)
                    if stage=='chunk':
                        report['status']='chunked_needs_review' if warnings else 'chunked'
                    else:
                        from ingestion.chroma_store import ChromaStore
                        from ingestion.elasticsearch_store import ElasticsearchStore
                        # Resolve Elasticsearch before creating any new vector records.
                        if elastic is None:
                            elastic=ElasticsearchStore(settings,service.revision)
                        if chroma is None:
                            chroma=ChromaStore(settings,service.revision)
                        generation=digest(file_hash+service.fingerprint+PIPELINE_VERSION+recipe+''.join(c.chunk_id for c in chunks))
                        report['generation']=generation
                        if previous.get('status') in ('indexed','indexed_needs_review') and previous.get('generation')==generation:
                            try:
                                if chroma.verify(chunks,generation)!=elastic.verify(chunks,generation):
                                    raise ValueError('Database ID mismatch.')
                                report.update(status='indexed',skipped_unchanged=True,embeddings_generated=0,
                                              chroma_records=len(chunks),elasticsearch_records=len(chunks))
                            except ValueError:
                                report['status']='repairing'
                        if report['status']!='indexed':
                            atomic_json(state_path,{**report,'status':'indexing'})
                            before=service.generated
                            vectors=service.embed(chunks)
                            report['embeddings_generated']=service.generated-before
                            chroma.upsert(chunks,vectors,generation)
                            elastic.upsert(chunks,generation)
                            # Reopen Chroma to verify persistence, not just in-memory state.
                            reopened=ChromaStore(settings,service.revision)
                            if reopened.verify(chunks,generation)!=elastic.verify(chunks,generation):
                                raise ValueError('Database ID mismatch.')
                            report.update(status='indexed',chroma_records=len(chunks),elasticsearch_records=len(chunks))
                        sku=next((c.product_sku for c in chunks if c.product_sku),None)
                        # Test using words from this document, not a hard-coded policy
                        # question that can never match an unrelated uploaded PDF.
                        smoke_question=' '.join(chunks[0].chunk_text.split()[:12])
                        report['keyword_smoke_ids']=[h['_id'] for h in elastic.smoke(generation,question=smoke_question,sku=sku)]
                        vector=service.model.encode([smoke_question],normalize_embeddings=True,show_progress_bar=False)[0].tolist()
                        report['vector_smoke_question']=smoke_question
                        report['vector_smoke_ids']=chroma.collection.query(query_embeddings=[vector],n_results=min(3,len(chunks)),
                            where={'generation':generation})['ids'][0]
                        if not report['keyword_smoke_ids'] or not report['vector_smoke_ids']:
                            raise ValueError('Storage smoke search returned no records.')
                        report['manual_review_required']=bool(warnings)
                        # Promote only after both stores, smoke checks and the
                        # durable per-document report have succeeded.
                        promotion=(settings.data_dir/'active_documents'/f'{document.document_id}.json',
                            {'generation':generation,'file_hash':file_hash,'chunk_ids':[c.chunk_id for c in chunks],
                             'embedding_model':settings.model,'embedding_revision':service.revision})
                        if warnings:
                            report['status']='indexed_needs_review'
                atomic_json(state_path,report)
                if promotion:
                    atomic_json(*promotion)
            except Exception as error:
                report.update(status='failed',error=f'{type(error).__name__}: {error}')
                atomic_json(state_path,report)
                log.exception('Document ingestion failed: %s',path.name)
            results.append(report)
            log.info(json.dumps(report,ensure_ascii=False))
    finally:
        if service:
            service.close()
        if elastic:
            elastic.close()
    atomic_json(settings.data_dir/'ingestion_report.json',results)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdfs',nargs='+',type=Path)
    parser.add_argument('--stage',choices=['extract','chunk','index'],default='index')
    parser.add_argument('--data-dir',type=Path)
    args=parser.parse_args()
    settings=Settings.from_env()
    if args.data_dir:
        settings=settings.model_copy(update={'data_dir':args.data_dir.resolve()})
    settings.data_dir.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(settings.data_dir/'ingestion.log',encoding='utf-8')])
    for handler in logging.getLogger().handlers:
        handler.setFormatter(JsonFormatter())
    logging.getLogger('elastic_transport').setLevel(logging.WARNING)
    try:
        with exclusive_run(settings.data_dir):
            reports=process(args.pdfs,settings,args.stage)
        return 1 if any(r['status']=='failed' for r in reports) else 0
    except Exception:
        log.exception('Pipeline failed')
        return 1


if __name__=='__main__':
    raise SystemExit(main())
