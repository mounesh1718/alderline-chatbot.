"""Elasticsearch BM25 storage with explicit mappings and bounded retries."""
from ingestion.chroma_store import metadata

MAPPINGS={'dynamic':'strict','properties':{
    **{k:{'type':'keyword'} for k in ['chunk_id','document_id','document_name','document_type','document_version',
       'product_sku','content_hash','embedding_model','embedding_revision','generation','chunk_type','extraction_method']},
    **{k:{'type':'text','fields':{'keyword':{'type':'keyword','ignore_above':512}}} for k in ['heading','subheading']},
    'chunk_text':{'type':'text','similarity':'BM25'},
    **{k:{'type':'integer'} for k in ['page_start','page_end','chunk_index','token_count','overlap_tokens']}}}


class ElasticsearchStore:
    def __init__(self,settings,revision):
        from elasticsearch import Elasticsearch
        self.settings,self.revision=settings,revision
        kwargs={'request_timeout':settings.timeout,'max_retries':settings.retries,'retry_on_timeout':True,
                'retry_on_status':(429,502,503,504)}
        if settings.es_api_key:
            kwargs['api_key']=settings.es_api_key
        if settings.es_ca_certs:
            kwargs['ca_certs']=settings.es_ca_certs
        self.client=Elasticsearch(settings.es_url,**kwargs)
        self.client.info()
        if not self.client.indices.exists(index=settings.index):
            self.client.indices.create(index=settings.index,mappings=MAPPINGS)
        actual=self.client.indices.get_mapping(index=settings.index)[settings.index]['mappings'].get('properties',{})
        if any(actual.get(k,{}).get('type')!=v['type'] for k,v in MAPPINGS['properties'].items()):
            raise ValueError('Existing Elasticsearch mapping is incompatible; use a new index. Nothing was deleted.')

    def upsert(self,chunks,generation):
        from elasticsearch.helpers import streaming_bulk
        actions=({'_op_type':'index','_index':self.settings.index,'_id':chunk.chunk_id,
                  '_source':{**metadata(chunk,self.settings.model,self.revision,generation),
                             'chunk_id':chunk.chunk_id,'chunk_text':chunk.chunk_text}} for chunk in chunks)
        for ok,result in streaming_bulk(self.client,actions,chunk_size=self.settings.batch_size,
                max_retries=self.settings.retries,initial_backoff=1,max_backoff=4,
                retry_on_status=(429,502,503,504),raise_on_error=False):
            if not ok:
                raise RuntimeError(f'Elasticsearch bulk item failed: {result}')
        self.client.indices.refresh(index=self.settings.index)

    def verify(self,chunks,generation):
        from elasticsearch.helpers import scan
        found={}
        for hit in scan(self.client,index=self.settings.index,query={'query':{'term':{'generation':generation}}}):
            found[hit['_id']]=hit['_source']
        if set(found)!={c.chunk_id for c in chunks}:
            raise ValueError('Elasticsearch generation ID/count mismatch.')
        for chunk in chunks:
            expected={**metadata(chunk,self.settings.model,self.revision,generation),'chunk_id':chunk.chunk_id,'chunk_text':chunk.chunk_text}
            if found[chunk.chunk_id]!=expected:
                raise ValueError(f'Elasticsearch read-back mismatch: {chunk.chunk_id}')
        return set(found)

    def smoke(self,generation,question='return deadline',sku=None):
        query={'bool':{'filter':[{'term':{'generation':generation}}],
                      'must':[{'match':{'chunk_text':question}}]}}
        if sku:
            query={'bool':{'filter':[{'term':{'generation':generation}}],
                           'must':[{'multi_match':{'query':sku,'fields':['product_sku','chunk_text']}}]}}
        return self.client.search(index=self.settings.index,query=query,size=3)['hits']['hits']

    def close(self):
        self.client.close()
