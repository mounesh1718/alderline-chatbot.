"""Shared request deadline, bounded calls and observable stage contracts."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass,field
import json
import logging
import os
import random
import time
from pydantic import BaseModel

logger=logging.getLogger('alderline.rag')
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate=False


class CircuitOpen(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(self,threshold=3,cooldown=30):
        self.threshold,self.cooldown=threshold,cooldown
        self.failures,self.opened=0,0.

    def check(self):
        if self.failures>=self.threshold and time.monotonic()-self.opened<self.cooldown:
            raise CircuitOpen('Service circuit is open.')

    def failed(self):
        self.failures+=1
        self.opened=time.monotonic()

    def success(self):
        self.failures=0


class Workers:
    """Queue is bounded even when an awaiting request times out.

    Executor work releases its slot on *actual completion*, not cancellation.
    This prevents timed-out CPU jobs from accumulating in an unbounded queue.
    """
    def __init__(self,limit):
        self.slots=asyncio.Semaphore(limit)
        self.pool=ThreadPoolExecutor(max_workers=limit,thread_name_prefix='rag-worker')

    async def run(self,function,*args):
        await self.slots.acquire()
        loop=asyncio.get_running_loop()
        try:
            future=loop.run_in_executor(self.pool,function,*args)
        except BaseException:
            self.slots.release()
            raise
        future.add_done_callback(lambda _:self.slots.release())
        return await asyncio.shield(future)

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)


@dataclass
class Trace:
    request_id: str
    session_ref: str
    deadline: float
    started: float=field(default_factory=time.monotonic)
    steps: dict=field(default_factory=lambda:{stage:'pending' for stage in [
        'validation','history','query_processing','input_tokens','corpus_snapshot','embedding','keyword_search',
        'semantic_search','rrf','reranking','evidence_validation','history_budget','token_budget',
        'generation','response_validation','history_update']})
    latency_ms: dict=field(default_factory=dict)
    selected_ids: list=field(default_factory=list)
    errors: dict=field(default_factory=dict)
    token_usage: list=field(default_factory=list)
    validation_failures: list=field(default_factory=list)
    retrieval_counts: dict=field(default_factory=dict)
    gemini_calls: int=0
    count_calls: int=0
    retry_count: int=0
    cache_hit: bool=False
    redis_cache_read: str='not_used'
    redis_cache_write: str='not_used'
    user_input_tokens: int|None=None
    estimated_input_tokens: int|None=None
    status: str='processing'
    state_store: object=None

    def remaining(self):
        return max(0.,self.deadline-time.monotonic())

    async def update(self,stage,status):
        if stage=='complete':
            self.steps={name:('skipped' if value=='pending' else value) for name,value in self.steps.items()}
        self.steps[stage]=status
        if self.state_store and self.remaining()>0:
            try:
                async with asyncio.timeout(self.remaining()):
                    await self.state_store.state(self,stage)
            except TimeoutError:
                self.errors['state_update']='request_deadline_reached'
        if os.getenv('RAG_LOG_STAGES','').lower() in ('1','true','yes'):
            logger.info(json.dumps({'request_id':self.request_id,'session_ref':self.session_ref,'stage':stage,
                                   'status':status,'elapsed_ms':round((time.monotonic()-self.started)*1000,2)}))

    async def stage(self,name,function,limit=None):
        await self.update(name,'processing')
        started=time.monotonic()
        try:
            async with asyncio.timeout(min(limit or self.remaining(),self.remaining())):
                value=await function()
            if isinstance(value,BaseModel):
                type(value).model_validate(value.model_dump())
            await self.update(name,'success')
            return value
        except BaseException as error:
            code=getattr(error,'code',None)
            self.errors[name]=type(error).__name__+(f'(HTTP {code})' if type(code) is int else '')
            await self.update(name,'failed')
            raise
        finally:
            self.latency_ms[name]=round((time.monotonic()-started)*1000,2)

    def summary(self):
        return {'request_id':self.request_id,'session_ref':self.session_ref,'status':self.status,
                'steps':self.steps,'latency_ms':{**self.latency_ms,'total':round((time.monotonic()-self.started)*1000,2)},
                'selected_chunk_ids':self.selected_ids,'token_usage':self.token_usage,
                'gemini_calls':self.gemini_calls,'count_calls':self.count_calls,'retry_count':self.retry_count,
                'cache_hit':self.cache_hit,'errors':self.errors,'validation_failures':self.validation_failures,
                'retrieval':self.retrieval_counts,'redis_cache_read':self.redis_cache_read,
                'redis_cache_write':self.redis_cache_write,'user_input_tokens':self.user_input_tokens,
                'estimated_input_tokens':self.estimated_input_tokens}


def log_summary(summary):
    """One readable block per request; JSON remains available for log collectors."""
    if os.getenv('RAG_LOG_FORMAT','').lower()=='json':
        logger.info(json.dumps(summary,ensure_ascii=False))
        return
    elapsed=summary['latency_ms'].get('total',0)
    retrieval=summary.get('retrieval',{})
    keyword='cached' if summary.get('redis_cache_read')=='hit' else retrieval.get('keyword_candidates','-')
    vector='cached' if summary.get('redis_cache_read')=='hit' else retrieval.get('semantic_candidates','-')
    lines=[f"\n--- Chat request {summary['request_id']} ---",
           f"Result: {summary['status']} | Time: {elapsed:.0f} ms | Retries: {summary['retry_count']}",
           f"Redis retrieval cache: {summary['redis_cache_read']} | Write: {summary['redis_cache_write']}",
           f"Rerank cache: {'hit' if retrieval.get('rerank_cache_hit') is True else 'miss' if retrieval.get('rerank_cache_hit') is False else 'not used'}",
           f"Passages: keyword={keyword}, vector={vector}, selected={retrieval.get('selected_chunks','-')}",
           f"Tokens: question={summary.get('user_input_tokens') if summary.get('user_input_tokens') is not None else 'unavailable'}, estimated input={summary.get('estimated_input_tokens') if summary.get('estimated_input_tokens') is not None else 'unavailable'}"]
    for item in summary.get('token_usage',[]):
        u=item.get('usage') or {}
        value=lambda key: u[key] if u.get(key) is not None else 'unavailable'
        lines.append(f"Gemini {item.get('call_type','call')}: input={value('prompt_token_count')}, output={value('candidates_token_count')}, thinking={value('thoughts_token_count')}, total={value('total_token_count')}")
    if not summary.get('token_usage'):
        lines.append('Gemini usage: not returned (no completed generation call)')
    errors=summary.get('errors') or {}
    failures=summary.get('validation_failures') or []
    validation_stage=summary.get('steps',{}).get('response_validation')
    validation_status=('issues detected' if failures else 'no issues recorded' if validation_stage=='success'
                       else 'not completed' if validation_stage in ('failed','processing','degraded') else 'not run')
    lines.append(f"Response validation: {validation_status} | Errors: {', '.join(f'{k}={v}' for k,v in errors.items()) if errors else 'none'}")
    lines.append('----------------------------------------')
    logger.info('\n'.join(lines))


async def provider_call(call,trace,breaker,timeout,retries=2):
    breaker.check()
    for attempt in range(retries+1):
        try:
            async with asyncio.timeout(min(timeout,trace.remaining())):
                result=await call()
            breaker.success()
            return result
        except Exception as error:
            breaker.failed()
            code=getattr(error,'code',getattr(error,'status_code',None))
            retryable=isinstance(error,(TimeoutError,ConnectionError)) or code in (429,500,502,503,504)
            if not retryable or attempt==retries:
                raise
            delay=min(4.,2**attempt+random.uniform(0,.25))
            response=getattr(error,'response',None)
            headers=getattr(response,'headers',{}) or {}
            try:
                delay=max(delay,float(headers.get('retry-after',0)))
            except (TypeError,ValueError):
                pass
            # Quota errors without a retry instruction are not spammed.
            if code==429 and not headers.get('retry-after'):
                raise
            if delay+1>=trace.remaining():
                raise
            trace.retry_count+=1
            await asyncio.sleep(delay)
