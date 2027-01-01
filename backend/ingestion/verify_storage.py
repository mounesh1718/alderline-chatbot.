"""Read both stores and export complete real representative vectors and records."""
import json

from config.ingestion_config import Settings
from ingestion.chroma_store import ChromaStore
from ingestion.elasticsearch_store import ElasticsearchStore
from ingestion.embedding_service import validate_vector
from ingestion.schemas import Chunk,atomic_json


def main():
    settings=Settings.from_env()
    reports=json.loads((settings.data_dir/'ingestion_report.json').read_text(encoding='utf-8'))
    revision=reports[0]['embedding_revision']
    chroma=ChromaStore(settings,revision)
    elastic=ElasticsearchStore(settings,revision)
    samples=[]
    active=set()
    try:
        for report in reports:
            chunks=[Chunk.model_validate_json(line) for line in open(report['chunk_path'],encoding='utf-8')]
            ids=chroma.verify(chunks,report['generation'])
            assert ids==elastic.verify(chunks,report['generation'])
            assert not active.intersection(ids)
            active.update(ids)
            chunk=chunks[0]
            record=chroma.collection.get(ids=[chunk.chunk_id],include=['documents','embeddings','metadatas'])
            vector=record['embeddings'][0].tolist()
            validate_vector(vector)
            hit=elastic.client.get(index=settings.index,id=chunk.chunk_id)['_source']
            samples.append({'chroma':{'id':chunk.chunk_id,'document':record['documents'][0],
                           'embedding':vector,'metadata':record['metadatas'][0]},'elasticsearch':hit})
        total_es=elastic.client.count(index=settings.index)['count']
        summary={'matching_active_ids':len(active),'chroma_total_records':chroma.collection.count(),
                 'elasticsearch_total_records':total_es,'dimensions':384,'collection':settings.collection,
                 'index':settings.index,'storage_path':str((settings.data_dir/'chroma_db').resolve()),
                 'elasticsearch_url':settings.es_url,'embedding_model':settings.model,'embedding_revision':revision}
        atomic_json(settings.data_dir/'samples'/'storage_records.json',samples)
        atomic_json(settings.data_dir/'storage_audit.json',summary)
        print(json.dumps(summary,indent=2))
    finally:
        elastic.close()


if __name__=='__main__':
    main()
