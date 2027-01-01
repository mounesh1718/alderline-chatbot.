"""Typed LangChain RunnableSequence for the online public support workflow."""
import asyncio
from collections import OrderedDict
import hashlib
import json
import logging
import re
import time

from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel,ConfigDict,Field

from rag.config import Settings
from rag.generation import Generation,BudgetError
from rag.reliability import Trace,Workers,logger,log_summary
from rag.retrieval import Corpus,Retrieval,fuse_part_rankings
from rag.routing import plan_query,SCOPE,SKU
from rag.schemas import ChatOutput,RetrievalBatch,Message,QueryPlan,Passage,Evidence,PromptPacket
from rag.state import StateStore
from rag.validation import select_evidence,validate_draft,only_absence_evidence

UNAVAILABLE="I'm unable to retrieve that information at the moment. Please try again shortly."
MISSING="I couldn't confirm that information from our available policies."


def missing_detail(question):
    """Identify the requested detail without generating an unsupported claim."""
    text=' '.join(question.split()).strip()
    if not text or len(text)>180 or re.search(r'\[(?:S|W)\d+\]|\b(?:RET|DMG|RFD|PRC|ZON|WAR|DEF|ESC|PRI|CAS|ADM)-\d{2}\b',text,re.I):
        return MISSING
    return "I couldn't confirm the answer to: "+text


class Context(BaseModel):
    model_config=ConfigDict(arbitrary_types_allowed=True,extra='forbid',validate_assignment=True)
    message: str
    session_id: str
    owner: str
    trace: Trace
    history: list[Message]=Field(default_factory=list)
    plan: QueryPlan|None=None
    corpus: Corpus|None=None
    ranked: list[Passage]=Field(default_factory=list)
    part_ranked: list[list[Passage]]=Field(default_factory=list)
    evidence: Evidence|None=None
    packet: PromptPacket|None=None
    output: ChatOutput|None=None
    degraded: bool=False
    debug: dict|None=None


class Runtime:
    def __init__(self,settings=None,generation=None,state=None,retrieval=None):
        self.settings=settings or Settings.from_env()
        self.workers=Workers(self.settings.model_concurrency)
        self.state=state or StateStore(self.settings)
        self.generation=generation or Generation(self.settings)
        self.retrieval=retrieval or Retrieval(self.settings,self.workers)
        self.traces={}
        self.inflight={}
        self.corpus_verifications={}
        # Scores are tied to the exact query and candidates and live only as
        # long as this worker's loaded reranker. Never cache failed reranking.
        self.rerank_cache=OrderedDict()
        self.workflow=(RunnableLambda(self.prepare).with_config(run_name='history_and_query')
                       |RunnableLambda(self.retrieve).with_config(run_name='parallel_hybrid_retrieval')
                       |RunnableLambda(self.select).with_config(run_name='evidence_and_budgets')
                       |RunnableLambda(self.answer).with_config(run_name='generation_and_validation'))

    def response(self,ctx,status,answer):
        return ChatOutput(request_id=ctx.trace.request_id,session_id=ctx.session_id,status=status,answer=answer)

    async def prepare(self,ctx):
        ctx.history=await ctx.trace.stage('history',lambda:self.state.history(ctx.owner))
        if not self.state.available:
            await ctx.trace.update('history','degraded')
        ctx.plan=await ctx.trace.stage('query_processing',self._plan(ctx))
        if ctx.plan.route=='clarification_required' and ctx.plan.follow_up:
            summary=await ctx.trace.stage('history_summary',lambda:self.state.summary(ctx.owner))
            if summary:
                # Extractive user context is never treated as policy evidence.
                ctx.history.append(Message(role='user',content='Earlier customer product context: '+summary))
                ctx.plan=await ctx.trace.stage('query_processing',self._plan(ctx))
        if ctx.plan.requires_retrieval:
            count=await ctx.trace.stage('input_tokens',lambda:self.generation.count(ctx.message,ctx.trace))
            ctx.trace.user_input_tokens=count
            if count>self.settings.max_user_tokens:
                raise BudgetError('Question exceeds the input token limit.')
            if count>self.settings.user_input_target_tokens:
                from rag.query_optimizer import remove_repeated_sentences
                # Use only exact-sentence deduplication. The original message
                # remains intact for generation and history.
                ctx.plan.search_query=remove_repeated_sentences(ctx.plan.search_query)
        if not ctx.plan.requires_retrieval:
            if ctx.plan.route=='demo_refund':
                # These are explicitly fictional public fixtures, never customer data.
                import refund_store
                identifier=re.search(r'\bR\d{2,12}\b',ctx.message,re.I).group().upper()
                result=await self.workers.run(refund_store.lookup,identifier)
                if result.get('status')=='found' and result.get('demo') is True:
                    record=result['record']
                    text=f"Demo refund {identifier}: {record['status']}."
                    if record.get('payment_method'):
                        text+=f" Payment method: {record['payment_method']}."
                elif result.get('status')=='not_found':
                    text='I could not find that demo return ID. Please check the ID.'
                else:
                    text=UNAVAILABLE
                ctx.output=self.response(ctx,'success',text)
            else:
                status='success' if ctx.plan.route=='greeting' else ctx.plan.route
                ctx.output=self.response(ctx,status,ctx.plan.immediate_answer)
        return ctx

    def _plan(self,ctx):
        async def invoke():
            return plan_query(ctx.message,ctx.history)
        return invoke

    async def verify_corpus(self,corpus):
        """Validate both actual stores once per immutable active-manifest snapshot.

        A failed path is recorded, not allowed to disable a healthy alternative.
        Search-time metadata/active-ID validation still applies to every result.
        """
        if corpus.fingerprint in self.corpus_verifications:
            return self.corpus_verifications[corpus.fingerprint]
        result={}
        try:
            await self.workers.run(self.retrieval.load,corpus)
            vector=await self.workers.run(lambda:self.retrieval.chroma.get(ids=list(corpus.ids),include=['metadatas','documents']))
            vector_ids=set(vector['ids'])
            if vector_ids!=set(corpus.ids):
                raise ValueError('Active vector records are missing.')
            for i,identifier in enumerate(vector['ids']):
                corpus.passage(identifier,vector['documents'][i],vector['metadatas'][i])
            result['chroma']='verified'
        except Exception as error:
            result['chroma']=type(error).__name__
        try:
            mapping=await self.retrieval.es.indices.get_mapping(index=self.settings.index)
            props=mapping[self.settings.index]['mappings']['properties']
            if props['chunk_id']['type']!='keyword' or props['chunk_text']['type']!='text':
                raise ValueError('Incompatible keyword index.')
            response=await self.retrieval.es.mget(index=self.settings.index,ids=list(corpus.ids))
            docs=response['docs']
            if {d['_id'] for d in docs if d.get('found')}!=set(corpus.ids):
                raise ValueError('Active keyword records are missing.')
            for doc in docs:
                corpus.passage(doc['_id'],doc['_source']['chunk_text'],doc['_source'])
            if result.get('chroma')=='verified':
                by_id={v['_id']:v['_source'] for v in docs}
                for i,identifier in enumerate(vector['ids']):
                    if by_id[identifier]['chunk_text']!=vector['documents'][i] or by_id[identifier]['content_hash']!=vector['metadatas'][i]['content_hash']:
                        raise ValueError('Database contents differ for active IDs.')
            result['elasticsearch']='verified'
        except Exception as error:
            result['elasticsearch']=type(error).__name__
        # Failures are retried on later requests; successful snapshots are cached.
        if all(v=='verified' for v in result.values()):
            self.corpus_verifications={corpus.fingerprint:result}
        return result

    async def warmup(self):
        try:
            corpus=Corpus(self.settings)
            await self.workers.run(self.retrieval.load,corpus)
            await self.workers.run(self.retrieval.load_reranker)
            checks=await self.verify_corpus(corpus)
            await self.state.safe(lambda:self.state.redis.ping())
            return all(value=='verified' for value in checks.values()) and self.state.available and self.generation.client is not None
        except Exception as error:
            logger.warning(json.dumps({'event':'rag_warmup_degraded','error_type':type(error).__name__}))
            return False

    async def retrieve(self,ctx):
        if ctx.output:
            return ctx
        ctx.corpus=await ctx.trace.stage('corpus_snapshot',lambda:self.workers.run(Corpus,self.settings),self.settings.search_timeout_seconds)
        if ctx.plan.subqueries:
            return await self.retrieve_parts(ctx)
        # An explicit offline audit can inspect consistency without putting scans on every request.
        key=hashlib.sha256(json.dumps([ctx.plan.search_query.lower(),ctx.corpus.fingerprint,self.settings.bm25_top_k,
            self.settings.semantic_top_k,self.settings.rrf_constant,self.settings.rrf_top_k,
            self.settings.embedding_model,ctx.corpus.revision,'public'],sort_keys=True).encode()).hexdigest()
        cacheable=not re.search(r'@|\b\d[\d ()+-]{7,}\d\b|\bR\d{2,}\b',ctx.plan.search_query)
        cached=await self.state.cache_get(key) if cacheable else None
        ctx.trace.redis_cache_read=('disabled for sensitive query' if not cacheable else
            'unavailable' if not self.state.available else 'hit' if cached else 'miss')
        if cached:
            batch=RetrievalBatch.model_validate(cached)
            # Redis is not an authority: revalidate cached records against active manifests.
            for p in batch.results:
                if p.chunk_id not in ctx.corpus.ids or (p.document_id,p.generation)!=ctx.corpus.ids[p.chunk_id]:
                    raise ValueError('Cached evidence is stale or unauthorized.')
            ctx.trace.cache_hit=True
            await ctx.trace.update('retrieval_cache','success')
            paths=[]
        else:
            async def work():
                return await self.retrieval.search(ctx.plan,ctx.corpus,ctx.trace)
            # Only public document retrieval is shared; no generated customer response/history is shared.
            if not cacheable:
                # Sensitive queries must not share even transient work across sessions.
                batch,paths=await work()
            else:
                task=self.inflight.get(key)
                if task is None:
                    task=asyncio.create_task(work())
                    self.inflight[key]=task
                    task.add_done_callback(lambda _:self.inflight.pop(key,None))
                batch,paths=await asyncio.shield(task)
            if cacheable and batch.status=='success':
                stored=await self.state.cache_set(key,batch.model_dump())
                ctx.trace.redis_cache_write='stored' if stored else 'unavailable'
            elif not cacheable:
                ctx.trace.redis_cache_write='disabled for sensitive query'
            else:
                ctx.trace.redis_cache_write='skipped for degraded search'
        ctx.degraded=batch.status!='success'
        ctx.ranked=batch.results
        ctx.trace.retrieval_counts={'keyword_candidates':sum(len(v.results) for v in paths if isinstance(v,RetrievalBatch) and v.search_type=='bm25'),
            'semantic_candidates':sum(len(v.results) for v in paths if isinstance(v,RetrievalBatch) and v.search_type=='semantic'),
            'fused_candidates':len(batch.results)}
        if cached:
            await ctx.trace.update('rrf','skipped')
        if ctx.debug is not None:
            ctx.debug['query_plan']=ctx.plan.model_dump()
            ctx.debug['retrieval_paths']=[v.model_dump() if isinstance(v,RetrievalBatch) else {'error_type':type(v).__name__} for v in paths]
            ctx.debug['rrf']=[p.model_dump() for p in ctx.ranked]
        if ctx.ranked:
            signature=hashlib.sha256(json.dumps([ctx.plan.search_query,ctx.corpus.fingerprint,
                self.settings.reranker_model,[p.model_dump() for p in ctx.ranked]],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            cached_ranked=self.rerank_cache.get(signature) if cacheable and not ctx.degraded else None
            if cached_ranked is not None:
                self.rerank_cache.move_to_end(signature)
                ctx.ranked=[p.model_copy(deep=True) for p in cached_ranked]
                pairs={}
                degraded=False
                ctx.trace.retrieval_counts['rerank_cache_hit']=True
                await ctx.trace.update('reranking','success')
            else:
                ctx.ranked,pairs,degraded=await self.retrieval.rerank(ctx.plan.search_query,ctx.ranked,ctx.trace)
                ctx.trace.retrieval_counts['rerank_cache_hit']=False
                if cacheable and not degraded and not ctx.degraded:
                    self.rerank_cache[signature]=[p.model_copy(deep=True) for p in ctx.ranked]
                    while len(self.rerank_cache)>128:
                        self.rerank_cache.popitem(last=False)
            ctx.degraded|=degraded
            if ctx.debug is not None:
                ctx.debug['cross_encoder']=pairs
                ctx.debug['reranked']=[p.model_dump() for p in ctx.ranked]
        return ctx

    async def retrieve_parts(self,ctx):
        """Search and rerank independent question parts without losing the original."""
        semaphore=asyncio.Semaphore(2)
        async def one(query):
            async with semaphore:
                match=SKU.search(query)
                part=ctx.plan.model_copy(update={'search_query':query,'original_query':query,'subqueries':[],
                    'sku':match.group().upper() if match else None})
                subtrace=Trace(ctx.trace.request_id,ctx.trace.session_ref,ctx.trace.deadline)
                batch,paths=await self.retrieval.search(part,ctx.corpus,subtrace)
                if not batch.results and ctx.trace.remaining()>4:
                    # One bounded retry with the customer's shared SKU context.
                    identifiers=' '.join(dict.fromkeys(SKU.findall(ctx.plan.search_query)))
                    focused=(query+' '+identifiers).strip()
                    if focused!=query:
                        retry=part.model_copy(update={'search_query':focused})
                        batch,paths=await self.retrieval.search(retry,ctx.corpus,subtrace)
                ranked,pairs,degraded=await self.retrieval.rerank(query,batch.results,subtrace) if batch.results else ([],{},False)
                return ranked,batch.status!='success' or degraded,paths,subtrace
        results=await asyncio.gather(*(one(q) for q in ctx.plan.subqueries),return_exceptions=True)
        if any(isinstance(result,BaseException) for result in results):
            raise RuntimeError('Could not retrieve every question part.')
        ctx.part_ranked=[result[0] for result in results]
        ctx.degraded=any(result[1] for result in results)
        ctx.ranked=fuse_part_rankings(ctx.part_ranked,self.settings.rrf_constant,self.settings.rrf_top_k)
        ctx.trace.redis_cache_read='not used for multi-part query'
        ctx.trace.retrieval_counts={'fused_candidates':len(ctx.ranked),'question_parts':len(results),
            'keyword_candidates':sum(len(p.results) for result in results for p in result[2] if isinstance(p,RetrievalBatch) and p.search_type=='bm25'),
            'semantic_candidates':sum(len(p.results) for result in results for p in result[2] if isinstance(p,RetrievalBatch) and p.search_type=='semantic')}
        for stage in ('keyword_search','semantic_search','embedding','rrf','reranking'):
            states=[result[3].steps.get(stage,'pending') for result in results]
            if any(state not in ('pending','skipped') for state in states):
                ctx.trace.latency_ms[stage]=max((result[3].latency_ms.get(stage,0) for result in results),default=0)
                await ctx.trace.update(stage,'degraded' if any(state in ('failed','degraded') for state in states) else 'success')
        if ctx.debug is not None:
            ctx.debug['subqueries']=ctx.plan.subqueries
            ctx.debug['part_ranked']=[[p.model_dump() for p in items] for items in ctx.part_ranked]
            ctx.debug['part_paths']=[[p.model_dump() if isinstance(p,RetrievalBatch) else {'error_type':type(p).__name__} for p in result[2]] for result in results]
        return ctx

    async def select(self,ctx):
        if ctx.output:
            return ctx
        async def choose():
            if ctx.part_ranked:
                part_evidence=[]
                for query,ranked in zip(ctx.plan.subqueries,ctx.part_ranked,strict=True):
                    match=SKU.search(query)
                    plan=ctx.plan.model_copy(update={'original_query':query,'search_query':query,
                        'subqueries':[],'sku':match.group().upper() if match else None})
                    part_evidence.append(select_evidence(plan,ranked,self.settings,ctx.degraded).selected_chunks)
                selected=[]
                required=[]
                for items in part_evidence:
                    if items:
                        p=items[0]
                        if p.chunk_id not in {v.chunk_id for v in selected}:
                            selected.append(p)
                        required.append(p.chunk_id)
                for position in range(1,max((len(items) for items in part_evidence),default=0)):
                    for items in part_evidence:
                        if len(selected)>=self.settings.final_top_k:
                            break
                        if position<len(items) and items[position].chunk_id not in {v.chunk_id for v in selected}:
                            selected.append(items[position])
                selected=[p.model_copy(update={'source_id':f'S{i+1}'}) for i,p in enumerate(selected[:self.settings.final_top_k])]
                source_by_chunk={p.chunk_id:p.source_id for p in selected}
                return Evidence(evidence_status='partial' if selected else 'insufficient',selected_chunks=selected,
                    checks={'required_chunks':','.join(dict.fromkeys(required)),
                            'part_primary_source_ids':json.dumps([source_by_chunk.get(items[0].chunk_id) if items else None for items in part_evidence]),
                            'parts_with_candidates':str(sum(bool(x) for x in part_evidence)),
                            'parts_total':str(len(part_evidence)),
                            'semantic_support':'unchecked_until_generation'})
            return select_evidence(ctx.plan,ctx.ranked,self.settings,ctx.degraded)
        ctx.evidence=await ctx.trace.stage('evidence_validation',choose)
        if not ctx.evidence.selected_chunks:
            ctx.output=self.response(ctx,'insufficient_evidence',missing_detail(ctx.message))
            return ctx
        ctx.history=await ctx.trace.stage('history_budget',lambda:self.generation.window(ctx.history,ctx.trace,ctx.plan.search_query))
        ctx.packet=await ctx.trace.stage('token_budget',lambda:self.generation.prompt(ctx.message,ctx.history,ctx.evidence,ctx.trace))
        ctx.trace.estimated_input_tokens=ctx.packet.counts.get('total')
        ctx.trace.selected_ids=[p.chunk_id for p in ctx.packet.evidence.selected_chunks]
        ctx.trace.retrieval_counts['selected_chunks']=len(ctx.trace.selected_ids)
        if ctx.debug is not None:
            ctx.debug['evidence']=ctx.packet.evidence.model_dump()
            ctx.debug['input_token_counts']=ctx.packet.counts
        return ctx

    async def answer(self,ctx):
        if ctx.output:
            return ctx
        correction=None
        rejected=[]
        for attempt in range(self.settings.max_regeneration_attempts+1):
            try:
                draft=await ctx.trace.stage('generation' if not attempt else 'regeneration',lambda:self.generation.generate(ctx.packet,ctx.trace,correction))
                async def validate():
                    return validate_draft(draft,ctx.packet)
                validation=await ctx.trace.stage('response_validation',validate)
                if 'Absence of a policy detail does not establish a prohibition' in validation.errors and not (ctx.plan and ctx.plan.subqueries):
                    if ctx.debug is not None:
                        ctx.debug['draft']=draft.model_dump()
                        ctx.debug['response_validation']=validation.model_dump()
                        ctx.debug['fallback_reason']='missing_detail_not_a_prohibition'
                    ctx.output=self.response(ctx,'insufficient_evidence',missing_detail(ctx.message))
                    return ctx
                if not validation.errors and only_absence_evidence(draft):
                    ctx.output=self.response(ctx,'insufficient_evidence',missing_detail(ctx.message))
                    if ctx.debug is not None:
                        ctx.debug['draft']=draft.model_dump()
                        ctx.debug['response_validation']=validation.model_dump()
                        ctx.debug['fallback_reason']='source_explicitly_describes_missing_information'
                    return ctx
                if not validation.errors and draft.answer_status not in ['insufficient_evidence','clarification_required','out_of_scope']:
                    # Degraded retrieval and financial/conditional answers get an independent semantic check.
                    risk=validation.requires_semantic_check or ctx.degraded or draft.answer_status=='partially_answered' or bool(re.search(r'fee|pay|price|cost|charge|amount|discount|pickup|refund|damage|approv|compatib|warrant|compare| and ',ctx.message,re.I))
                    if validation.requires_semantic_check and not self.settings.semantic_verification:
                        validation.errors.append('Complete answer requires semantic verification')
                    if self.settings.semantic_verification and risk:
                        verified=await ctx.trace.stage('semantic_verification',lambda:self.generation.verify(draft,ctx.packet,ctx.trace))
                        validation.answer_relevant=verified.relevant
                        validation.conditions_preserved=verified.conditions_preserved
                        validation.grounding_status='model_verified' if verified.supported else 'unsupported'
                        if not (verified.supported and verified.relevant and verified.conditions_preserved):
                            validation.errors.append('Semantic evidence or condition verification failed')
                if ctx.debug is not None:
                    ctx.debug['draft']=draft.model_dump()
                    ctx.debug['response_validation']=validation.model_dump()
                if not validation.errors:
                    if draft.answer_status=='insufficient_evidence':
                        ctx.output=self.response(ctx,'insufficient_evidence',missing_detail(ctx.message))
                    elif draft.answer_status=='out_of_scope':
                        ctx.output=self.response(ctx,'out_of_scope',SCOPE)
                    else:
                        status='success' if draft.answer_status=='answered' else draft.answer_status
                        ctx.output=self.response(ctx,status,draft.answer)
                    return ctx
                correction=validation.errors
                if draft.claims and not draft.requires_human_review:
                    rejected.append(draft)
                ctx.trace.validation_failures.append({'attempt':attempt+1,'errors':validation.errors})
            except BudgetError:
                raise
            except ValueError:
                correction=['Return valid, complete structured output with exact evidence quotes and no unsupported claims']
                ctx.trace.validation_failures.append({'attempt':attempt+1,'errors':correction})
        # Never salvage a claim solely because its citation exists. Verify the
        # claim against only its own evidence, both deterministically and with
        # the independent semantic verifier, before returning a partial answer.
        if self.settings.semantic_verification:
            for draft in reversed(rejected):
                for claim in draft.claims:
                    if ctx.trace.remaining()<3:
                        break
                    sources=[p for p in ctx.packet.evidence.selected_chunks if p.source_id in claim.source_ids]
                    if not sources or {p.source_id for p in sources}!=set(claim.source_ids):
                        continue
                    candidate=draft.model_copy(update={'answer':claim.text,'answer_status':'answered',
                        'source_ids':claim.source_ids,'claims':[claim],'requires_human_review':False})
                    packet=ctx.packet.model_copy(update={'evidence':ctx.packet.evidence.model_copy(update={'selected_chunks':sources})})
                    check=validate_draft(candidate,packet)
                    if check.errors or only_absence_evidence(candidate):
                        continue
                    try:
                        verified=await ctx.trace.stage('partial_verification',lambda:self.generation.verify(candidate,packet,ctx.trace))
                    except Exception:
                        continue
                    if verified.supported and verified.relevant and verified.conditions_preserved:
                        missing='I could not confirm the remaining details from the available information.'
                        try:
                            primaries=json.loads(ctx.packet.evidence.checks.get('part_primary_source_ids','[]'))
                            parts=ctx.plan.subqueries if ctx.plan else []
                            remaining=[part for part,primary in zip(parts,primaries,strict=True) if primary not in claim.source_ids]
                            if len(remaining)==1 and len(remaining[0])<=200 and not re.search(r'\[(?:S|W)\d+\]|\b(?:RET|DMG|RFD|PRC|ZON|WAR|DEF|ESC|PRI|CAS|ADM)-\d{2}\b',remaining[0],re.I):
                                missing='I could not confirm this part: '+remaining[0]
                        except (ValueError,TypeError):
                            pass
                        ctx.output=self.response(ctx,'partially_answered',claim.text+' '+missing)
                        return ctx
        ctx.output=self.response(ctx,'review_required','I could not verify a reliable answer. Please contact Alderline support for confirmation.')
        return ctx

    async def run(self,message,session_id,owner,request_id,debug=None):
        trace=Trace(request_id,hashlib.sha256(owner.encode()).hexdigest()[:16],time.monotonic()+self.settings.total_request_timeout_seconds,state_store=self.state)
        ctx=Context(message=message,session_id=session_id,owner=owner,trace=trace,debug=debug)
        try:
            async with asyncio.timeout(self.settings.total_request_timeout_seconds):
                await trace.update('validation','success')
                ctx=await self.workflow.ainvoke(ctx,config={'callbacks':[],'metadata':{'request_id':request_id}})
                if ctx.output.status not in ['temporarily_unavailable','review_required']:
                    await trace.stage('history_update',lambda:self.state.append(owner,message,ctx.output.answer))
                    if not self.state.available:
                        await trace.update('history_update','degraded')
        except BudgetError:
            ctx.output=self.response(ctx,'clarification_required','Please shorten your question or ask one part at a time.')
        except asyncio.CancelledError:
            # Cancellation is not an ordinary Exception. Persist a terminal
            # state before propagating it so abandoned requests do not remain
            # marked processing until their Redis TTL expires.
            trace.status='cancelled'
            trace.errors['pipeline']='CancelledError'
            await trace.update('complete','degraded')
            summary=trace.summary()
            self.traces[request_id]=summary
            while len(self.traces)>200:
                self.traces.pop(next(iter(self.traces)))
            log_summary(summary)
            raise
        except Exception as error:
            trace.errors['pipeline']=type(error).__name__
            ctx.output=self.response(ctx,'temporarily_unavailable',UNAVAILABLE)
        trace.status=ctx.output.status
        await trace.update('complete','success' if trace.status=='success' else 'degraded')
        summary=trace.summary()
        self.traces[request_id]=summary
        while len(self.traces)>200:
            self.traces.pop(next(iter(self.traces)))
        log_summary(summary)
        if debug is not None:
            debug.update(ctx.debug or {})
            debug['trace']=summary
        return ctx.output

    async def close(self):
        tasks=list(self.inflight.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks,return_exceptions=True)
        await self.retrieval.close()
        await self.state.close()
        await self.generation.close()
        self.workers.close()
