"""One local BGE model per pipeline worker and a revision-specific disk cache."""
import json
import math
import sqlite3

from ingestion.schemas import digest


def validate_vector(vector):
    if len(vector)!=384 or any(not math.isfinite(float(v)) for v in vector):
        raise ValueError('Expected 384 finite embedding values.')
    norm=math.sqrt(sum(float(v)**2 for v in vector))
    if abs(norm-1)>.001:
        raise ValueError('Embedding must be nonzero and L2 normalized.')


class EmbeddingService:
    def __init__(self,settings):
        from transformers import AutoTokenizer
        from huggingface_hub import hf_hub_download
        from pathlib import Path
        from sentence_transformers import SentenceTransformer
        self.settings=settings
        config_path=Path(hf_hub_download(settings.model,'config.json',revision=settings.revision))
        self.revision=config_path.parent.name
        if len(self.revision)!=40 or any(c not in '0123456789abcdef' for c in self.revision):
            raise ValueError('Cannot resolve immutable embedding model revision.')
        self.tokenizer=AutoTokenizer.from_pretrained(settings.model,revision=self.revision)
        self.model=SentenceTransformer(settings.model,revision=self.revision,device='cpu')
        if self.model.get_sentence_embedding_dimension()!=384:
            raise ValueError('Configured model must generate 384 dimensions.')
        self.fingerprint=digest(f'{settings.model}:{self.revision}:normalized:384')
        settings.data_dir.mkdir(parents=True,exist_ok=True)
        self.cache=sqlite3.connect(settings.data_dir/'embedding_cache.sqlite3')
        self.cache.execute('CREATE TABLE IF NOT EXISTS embeddings (cache_key TEXT PRIMARY KEY, vector TEXT NOT NULL)')
        self.generated=0

    def embed(self,chunks):
        vectors=[None]*len(chunks)
        missing=[]
        keys=[]
        for i,chunk in enumerate(chunks):
            actual=len(self.tokenizer.encode(chunk.embedding_text,add_special_tokens=True))
            if actual!=chunk.token_count or actual>min(self.settings.chunk_size,self.model.max_seq_length):
                raise ValueError(f'{chunk.chunk_id}: token count mismatch or model truncation risk.')
            key=digest(self.fingerprint+chunk.content_hash)
            keys.append(key)
            found=self.cache.execute('SELECT vector FROM embeddings WHERE cache_key=?',(key,)).fetchone()
            if found:
                vectors[i]=json.loads(found[0])
                validate_vector(vectors[i])
            else:
                missing.append(i)
        for offset in range(0,len(missing),self.settings.batch_size):
            indices=missing[offset:offset+self.settings.batch_size]
            result=self.model.encode([chunks[i].embedding_text for i in indices],batch_size=self.settings.batch_size,
                normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
            if len(result)!=len(indices):
                raise ValueError('Embedding result count mismatch.')
            for i,vector in zip(indices,result):
                vector=vector.tolist()
                validate_vector(vector)
                vectors[i]=vector
                self.cache.execute('INSERT OR REPLACE INTO embeddings VALUES (?,?)',(keys[i],json.dumps(vector)))
                self.generated+=1
            self.cache.commit()
        return vectors

    def close(self):
        self.cache.close()
