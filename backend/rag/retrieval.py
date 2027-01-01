"""Read-only active-generation retrieval; no indexing on the request path."""
import asyncio
import hashlib
import json
import math
import re
from pathlib import Path
import threading

from ingestion.embedding_service import validate_vector
from rag.reliability import CircuitBreaker
from rag.schemas import Passage,RetrievalBatch


class Corpus:
    def __init__(self,settings):
        self.settings=settings
        self.manifests={}
        for path in sorted((settings.data_dir/'active_documents').glob('*.json')):
            document=path.stem
            if document not in settings.public_documents:
                continue
            record=json.loads(path.read_text(encoding='utf-8'))
            if not record.get('generation') or not record.get('chunk_ids'):
                raise ValueError('Invalid active manifest.')
            if record['embedding_model']!=settings.embedding_model:
                raise ValueError('Query embedding model differs from ingestion.')
            self.manifests[document]=record
        revisions={v['embedding_revision'] for v in self.manifests.values()}
        if len(revisions)!=1:
            raise ValueError('Missing corpus or incompatible embedding revisions.')
        self.revision=next(iter(revisions))
        self.ids={identifier:(document,m['generation']) for document,m in self.manifests.items() for identifier in m['chunk_ids']}
        self.generations=sorted(m['generation'] for m in self.manifests.values())
        self.fingerprint=hashlib.sha256(json.dumps(self.manifests,sort_keys=True).encode()).hexdigest()

    def passage(self,identifier,text,metadata,**scores):
        if identifier not in self.ids or (metadata.get('document_id'),metadata.get('generation'))!=self.ids[identifier]:
            raise ValueError('Unauthorized or inactive document result.')
        if metadata.get('embedding_model')!=self.settings.embedding_model or metadata.get('embedding_revision')!=self.revision:
            raise ValueError('Retrieval embedding configuration mismatch.')
        required=['document_id','document_name','document_version','generation','page_start','page_end','content_hash','extraction_method']
        values={key:metadata[key] for key in required}
        return Passage(chunk_id=identifier,text=text,**values,
            **{k:metadata.get(k) for k in ['heading','subheading','product_sku']},**scores)


def fuse(keyword,semantic,k=60,limit=15):
    candidates={}
    for label,items in [('bm25',keyword),('semantic',semantic)]:
        seen=set()
        for rank,passage in enumerate(items,1):
            if passage.chunk_id in seen:
                continue
            seen.add(passage.chunk_id)
            old=candidates.get(passage.chunk_id)
            identity_fields=['text','content_hash','generation','document_id','document_name','document_version',
                             'page_start','page_end','heading','subheading','product_sku']
            if old and any(getattr(old,key)!=getattr(passage,key) for key in identity_fields):
                raise ValueError('Conflicting content for an identical chunk ID.')
            if old is None:
                old=passage.model_copy(update={'rrf_score':0.})
                candidates[passage.chunk_id]=old
            old.rrf_score+=1/(k+rank)
            setattr(old,label+'_rank',rank)
            if label=='semantic':
                old.cosine_distance=passage.cosine_distance
            else:
                old.bm25_score=passage.bm25_score
    return sorted(candidates.values(),key=lambda p:(-p.rrf_score,p.chunk_id))[:limit]


def fuse_part_rankings(rankings,k=60,limit=15):
    """RRF across independently reranked parts, deduplicated by chunk ID."""
    merged={}
    identity=('text','content_hash','generation','document_id','document_name','document_version',
              'page_start','page_end','heading','subheading','product_sku')
    for ranking in rankings:
        seen=set()
        for rank,p in enumerate(ranking,1):
            if p.chunk_id in seen:
                continue
            seen.add(p.chunk_id)
            old=merged.get(p.chunk_id)
            if old and any(getattr(old,key)!=getattr(p,key) for key in identity):
                raise ValueError('Conflicting content for an identical chunk ID.')
            if old is None:
                old=p.model_copy(update={'rrf_score':0.})
                merged[p.chunk_id]=old
            old.rrf_score+=1/(k+rank)
    return sorted(merged.values(),key=lambda p:(-p.rrf_score,p.chunk_id))[:limit]


class Retrieval:
    def __init__(self,settings,workers):
        from elasticsearch import AsyncElasticsearch
        self.settings,self.workers=settings,workers
        self.chroma=None
        self.embedder=None
        self.tokenizer=None
        self.reranker=None
        self.loaded_revision=None
        self.load_lock=threading.Lock()
        self.pair_trace=[]
        self.inventory_fingerprint=None
        self.product_pages={}
        self.product_headings={}
        self.inventory_lock=asyncio.Lock()
        self.breakers={name:CircuitBreaker() for name in ['bm25','semantic','reranking']}
        options={'request_timeout':settings.search_timeout_seconds,'max_retries':settings.max_retries,
                 'retry_on_timeout':True,'retry_on_status':(429,502,503,504)}
        if settings.es_api_key:
            options['api_key']=settings.es_api_key
        if settings.es_ca_certs:
            options['ca_certs']=settings.es_ca_certs
        self.es=AsyncElasticsearch(settings.es_url,**options)

    def build_inventory(self,records,corpus):
        pages={}
        headings={}
        for identifier,text,metadata in records:
            if identifier not in corpus.ids or (metadata.get('document_id'),metadata.get('generation'))!=corpus.ids[identifier]:
                continue
            if not metadata.get('document_id','').endswith('catalog-and-care-guide'):
                continue
            match=re.search(r'\|\s*Order identifier\s*\|\s*([A-Z][A-Z0-9-]+)\s*\|',text)
            if match:
                key=(metadata['document_id'],metadata['page_start'])
                pages.setdefault(key,set()).add(match.group(1))
                headings[match.group(1)]=metadata.get('heading')
        self.product_pages={key:next(iter(values)) for key,values in pages.items() if len(values)==1}
        self.product_headings=headings
        self.inventory_fingerprint=corpus.fingerprint

    async def inventory(self,corpus):
        if self.inventory_fingerprint==corpus.fingerprint:
            return
        async with self.inventory_lock:
            if self.inventory_fingerprint==corpus.fingerprint:
                return
            response=await self.es.search(index=self.settings.index,size=len(corpus.ids),query={
                'bool':{'filter':[{'terms':{'generation':corpus.generations}}],
                        'must':[{'match_phrase':{'chunk_text':'Order identifier'}}]}})
            self.build_inventory([(h['_id'],h['_source']['chunk_text'],h['_source']) for h in response['hits']['hits']],corpus)

    def enrich(self,passage):
        if passage.page_start==passage.page_end:
            identity=self.product_pages.get((passage.document_id,passage.page_start))
            if identity:
                return passage.model_copy(update={'catalog_product_sku':identity})
        return passage

    def load(self,corpus):
        import chromadb
        from sentence_transformers import SentenceTransformer,CrossEncoder
        from transformers import AutoTokenizer
        with self.load_lock:
            if self.chroma is None:
                if not (self.settings.chroma_directory/'chroma.sqlite3').exists():
                    raise ValueError('Ingestion database is missing.')
                self.chroma=chromadb.PersistentClient(path=str(self.settings.chroma_directory)).get_collection(self.settings.collection,embedding_function=None)
            meta=self.chroma.metadata or {}
            if meta.get('embedding_model')!=self.settings.embedding_model or meta.get('embedding_revision')!=corpus.revision or meta.get('hnsw:space')!='cosine':
                raise ValueError('Incompatible Chroma collection.')
            if (self.chroma.configuration.get('hnsw') or {}).get('space')!='cosine':
                raise ValueError('Actual Chroma distance configuration is not cosine.')
            if self.inventory_fingerprint!=corpus.fingerprint:
                raw=self.chroma.get(ids=list(corpus.ids),include=['documents','metadatas'])
                self.build_inventory(list(zip(raw['ids'],raw['documents'],raw['metadatas'],strict=True)),corpus)
            if self.loaded_revision and self.loaded_revision!=corpus.revision:
                raise ValueError('Embedding revision changed; restart worker before serving this corpus.')
            if self.embedder is None:
                self.tokenizer=AutoTokenizer.from_pretrained(self.settings.embedding_model,revision=corpus.revision)
                self.embedder=SentenceTransformer(self.settings.embedding_model,revision=corpus.revision,device='cpu')
                self.loaded_revision=corpus.revision
            return True

    def vector(self,query,corpus):
        self.load(corpus)
        # BGE's documented query instruction; never added to stored passages.
        text='Represent this sentence for searching relevant passages: '+query
        if len(self.tokenizer.encode(text))>self.embedder.max_seq_length:
            raise ValueError('Query exceeds BGE capacity; ask a shorter question.')
        vector=self.embedder.encode([text],normalize_embeddings=True,show_progress_bar=False)[0].tolist()
        validate_vector(vector)
        return vector

    def semantic_sync(self,vector,corpus):
        result=self.chroma.query(query_embeddings=[vector],n_results=min(self.settings.semantic_top_k,len(corpus.ids)),
            where={'generation':{'$in':corpus.generations}},include=['documents','metadatas','distances'])
        passages=[]
        for identifier,text,meta,distance in zip(result['ids'][0],result['documents'][0],result['metadatas'][0],result['distances'][0],strict=True):
            if not math.isfinite(distance):
                raise ValueError('Invalid cosine distance.')
            passages.append(self.enrich(corpus.passage(identifier,text,meta,semantic_rank=len(passages)+1,cosine_distance=float(distance))))
        return RetrievalBatch(search_type='semantic',results=passages)

    async def keyword(self,query,sku,corpus):
        await self.inventory(corpus)
        should=[{'multi_match':{'query':query,'fields':['heading^3','subheading^2','chunk_text'],'type':'best_fields'}}]
        if sku:
            should.append({'term':{'product_sku':{'value':sku,'boost':8}}})
            for (document,page),identity in self.product_pages.items():
                if identity==sku:
                    should.append({'constant_score':{'filter':{'bool':{'filter':[
                        {'term':{'document_id':document}},{'term':{'page_start':page}}]}},'boost':5}})
        response=await self.es.search(index=self.settings.index,size=self.settings.bm25_top_k,query={
            'bool':{'filter':[{'terms':{'generation':corpus.generations}},{'terms':{'document_id':list(corpus.manifests)}}],
                    'should':should,'minimum_should_match':1}})
        passages=[]
        for hit in response['hits']['hits']:
            score=float(hit['_score'])
            if not math.isfinite(score):
                raise ValueError('Invalid BM25 score.')
            passages.append(self.enrich(corpus.passage(hit['_id'],hit['_source']['chunk_text'],hit['_source'],bm25_rank=len(passages)+1,bm25_score=score)))
        return RetrievalBatch(search_type='bm25',results=passages)

    async def search(self,plan,corpus,trace):
        async def keyword():
            self.breakers['bm25'].check()
            result=await self.keyword(plan.search_query,plan.sku,corpus)
            self.breakers['bm25'].success()
            return result
        async def semantic():
            self.breakers['semantic'].check()
            vector=await trace.stage('embedding',lambda:self.workers.run(self.vector,plan.search_query,corpus),self.settings.search_timeout_seconds)
            result=await self.workers.run(self.semantic_sync,vector,corpus)
            self.breakers['semantic'].success()
            return result
        paths=await asyncio.gather(trace.stage('keyword_search',keyword,self.settings.search_timeout_seconds),
                                  trace.stage('semantic_search',semantic,self.settings.search_timeout_seconds),return_exceptions=True)
        valid=[]
        for name,value in zip(['bm25','semantic'],paths):
            if isinstance(value,BaseException):
                self.breakers[name].failed()
                valid.append([])
            else:
                valid.append(value.results)
        if all(isinstance(v,BaseException) for v in paths):
            raise RuntimeError('Both retrieval services are unavailable.')
        rrf_degraded=False
        async def merge():
            return RetrievalBatch(search_type='hybrid',results=fuse(*valid,self.settings.rrf_constant,self.settings.rrf_top_k))
        try:
            results=(await trace.stage('rrf',merge)).results
        except ValueError:
            # An identical ID with contradictory content must never be trusted.
            raise
        except Exception:
            results=valid[0] or valid[1]
            rrf_degraded=True
            await trace.update('rrf','degraded')
        return RetrievalBatch(search_type='hybrid',results=results,
                              status='degraded' if rrf_degraded or any(isinstance(v,BaseException) for v in paths) else 'success'),paths

    def load_reranker(self):
        from sentence_transformers import CrossEncoder
        with self.load_lock:
            if self.reranker is None:
                self.reranker=CrossEncoder(self.settings.reranker_model,device='cpu')

    def rerank_sync(self,query,passages):
        self.load_reranker()
        tokenizer=self.reranker.tokenizer
        capacity=min(getattr(self.reranker,'max_length',None) or 512,512)
        query_tokens=len(tokenizer.encode(query,add_special_tokens=False))
        budget=capacity-query_tokens-tokenizer.num_special_tokens_to_add(pair=True)
        if budget<32:
            raise ValueError('Reranking query leaves insufficient room for evidence.')
        pairs,owners=[],[]
        for index,passage in enumerate(passages):
            context='\n'.join(v for v in (passage.heading,passage.subheading,passage.catalog_product_sku,passage.text) if v)
            tokens=tokenizer(context,add_special_tokens=False,return_offsets_mapping=True)
            offsets=tokens['offset_mapping']
            start=0
            while start<len(offsets):
                end=min(start+budget,len(offsets))
                window=context[offsets[start][0]:offsets[end-1][1]]
                # Tokenization at new text edges can differ: shrink a window if needed.
                while len(tokenizer.encode(query,window))>capacity:
                    end-=1
                    if end<=start:
                        raise ValueError('Cannot construct bounded reranking pair.')
                    window=context[offsets[start][0]:offsets[end-1][1]]
                pairs.append((query,window)); owners.append(index)
                if end==len(offsets):
                    break
                start=max(start+1,end-min(32,budget//4))
        scores=self.reranker.predict(pairs,batch_size=8,show_progress_bar=False)
        if len(scores)!=len(pairs) or any(not math.isfinite(float(s)) for s in scores):
            raise ValueError('Reranking output is invalid.')
        best={}
        for index,score in zip(owners,scores):
            best[index]=max(best.get(index,-math.inf),float(score))
        # Full original chunks survive passage-window inference.
        return sorted([p.model_copy(update={'relevance_score':best[i]}) for i,p in enumerate(passages)],
                      key=lambda p:(-p.relevance_score,p.chunk_id)),{'pairs':[list(p) for p in pairs],'scores':[float(s) for s in scores],'owner_ids':[passages[i].chunk_id for i in owners]}

    async def rerank(self,query,passages,trace):
        try:
            self.breakers['reranking'].check()
            ranked,pairs=await trace.stage('reranking',lambda:self.workers.run(self.rerank_sync,query,passages),self.settings.search_timeout_seconds)
            self.breakers['reranking'].success()
            return ranked,pairs,False
        except Exception:
            self.breakers['reranking'].failed()
            await trace.update('reranking','degraded')
            return passages,{},True

    async def close(self):
        await self.es.close()
