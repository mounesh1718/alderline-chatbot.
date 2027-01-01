"""Dedicated local Chroma collection; never touches the legacy policy index."""
from ingestion.embedding_service import validate_vector


def metadata(chunk,model,revision,generation):
    values=chunk.model_dump(exclude={'chunk_id','chunk_text','embedding_text','source_block_ids','previous_chunk_id','next_chunk_id'})
    values.update(embedding_model=model,embedding_revision=revision,generation=generation)
    return {key:value for key,value in values.items() if value is not None}


class ChromaStore:
    def __init__(self,settings,revision):
        import chromadb
        self.settings,self.revision=settings,revision
        self.client=chromadb.PersistentClient(path=str(settings.data_dir/'chroma_db'))
        expected={'hnsw:space':'cosine','embedding_model':settings.model,'embedding_revision':revision}
        self.collection=self.client.get_or_create_collection(settings.collection,metadata=expected,embedding_function=None)
        if any(self.collection.metadata.get(k)!=v for k,v in expected.items()):
            raise ValueError('Existing ingestion collection uses a different model/revision/distance. Use a new collection; no index was deleted.')

    def upsert(self,chunks,vectors,generation):
        if len(chunks)!=len(vectors):
            raise ValueError('Chunk/vector count mismatch.')
        for vector in vectors:
            validate_vector(vector)
        for start in range(0,len(chunks),self.settings.batch_size):
            batch=chunks[start:start+self.settings.batch_size]
            self.collection.upsert(ids=[c.chunk_id for c in batch],documents=[c.chunk_text for c in batch],
                embeddings=vectors[start:start+len(batch)],metadatas=[metadata(c,self.settings.model,self.revision,generation) for c in batch])

    def verify(self,chunks,generation):
        expected={c.chunk_id:c for c in chunks}
        found=self.collection.get(where={'generation':generation},include=['documents','metadatas','embeddings'])
        if set(found['ids'])!=set(expected) or len(found['ids'])!=len(expected):
            raise ValueError('Chroma generation ID/count mismatch.')
        for i,identifier in enumerate(found['ids']):
            chunk=expected[identifier]
            validate_vector(found['embeddings'][i])
            if found['documents'][i]!=chunk.chunk_text or found['metadatas'][i]!=metadata(chunk,self.settings.model,self.revision,generation):
                raise ValueError(f'Chroma read-back mismatch: {identifier}')
        return set(found['ids'])
