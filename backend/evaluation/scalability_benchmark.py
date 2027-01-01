"""Local ASGI benchmark: real search/models, fake Gemini and emulated Redis.

This does not measure Gemini latency or production Redis and never writes indexes.
"""
import argparse
import asyncio
import json
import logging
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

import fakeredis.aioredis
import httpx
import psutil
from fastapi import FastAPI
from langchain_core.runnables import RunnableLambda

from rag.api import install
from rag.pipeline import Runtime
from rag.reliability import logger
from rag.schemas import PromptPacket
from rag.state import StateStore

QUESTIONS=['What is the standard return window for eligible items?',
           'Which shade fits LMP-D2 revision R2?',
           'How long are ordinary return inspection photos retained?',
           'Can I report damaged Final Sale glasses for pickup?']


class StubGeneration:
    client=object()
    async def count(self,text,trace,**kwargs): return 20
    async def window(self,history,trace,query=None): return history
    async def prompt(self,question,history,evidence,trace):
        return PromptPacket(user_question=question,system='stub',contents='stub',counts={},evidence=evidence,history=history)
    async def close(self): pass


def percentile(values,p):
    ordered=sorted(values)
    return ordered[max(0,int(len(ordered)*p+.999)-1)]


async def main(args):
    logger.setLevel(logging.ERROR)
    runtime=Runtime(generation=StubGeneration())
    # ASGITransport uses one loopback IP for every client; prevent its shared
    # IP quota from dominating this isolated inference capacity measurement.
    runtime.settings.rate_limit_per_minute=1000
    runtime.state=StateStore(runtime.settings,fakeredis.aioredis.FakeRedis(decode_responses=True))
    async def fake_answer(ctx):
        if not ctx.output:
            ctx.output=runtime.response(ctx,'success','Stub answer for local performance measurement.')
        return ctx
    runtime.workflow=(RunnableLambda(runtime.prepare)|RunnableLambda(runtime.retrieve)|RunnableLambda(runtime.select)|RunnableLambda(fake_answer))
    app=FastAPI();install(app);app.state.rag_runtime=runtime
    process=psutil.Process(); process.cpu_percent(None)
    await runtime.warmup()
    transport=httpx.ASGITransport(app=app)
    clients=[httpx.AsyncClient(transport=transport,base_url='http://testserver') for _ in range(args.concurrency)]
    rows=[]
    ingestion=None
    async def batch(phase):
        for offset in range(0,args.samples,args.concurrency):
            async def request(i):
                start=time.perf_counter()
                try:
                    r=await clients[i%len(clients)].post('/api/chat',json={'message':QUESTIONS[i%len(QUESTIONS)]})
                    data=r.json(); status=data.get('status'); trace=runtime.traces.get(data.get('request_id'),{})
                    rows.append({'phase':phase,'elapsed_ms':round((time.perf_counter()-start)*1000,2),
                                 'http':r.status_code,'status':status,'cache_hit':trace.get('cache_hit'),
                                 'ingestion_active':ingestion is not None and ingestion.poll() is None,
                                 'selected_chunks':trace.get('retrieval',{}).get('selected_chunks'),
                                 'stages_ms':trace.get('latency_ms',{})})
                except Exception as error:
                    rows.append({'phase':phase,'elapsed_ms':round((time.perf_counter()-start)*1000,2),
                                 'error_type':type(error).__name__})
            await asyncio.gather(*(request(i) for i in range(offset,min(offset+args.concurrency,args.samples))))
    start=time.perf_counter()
    try:
        if args.ingest:
            ingestion=subprocess.Popen([sys.executable,'-m','ingestion.ingestion_pipeline',
                'data/raw/Alderline_Store_Policy_Handbook.pdf','data/raw/Alderline_Product_Catalog_and_Care_Guide.pdf',
                '--stage','extract','--data-dir','data/scalability_ingest_concurrent'],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        await batch('cold');await batch('warm')
        wall=time.perf_counter()-start
        summaries={}
        for phase in ('cold','warm'):
            items=[x for x in rows if x['phase']==phase]; times=[x['elapsed_ms'] for x in items]
            summaries[phase]={'samples':len(items),'p50_ms':statistics.median(times),'p95_ms':percentile(times,.95),
                'errors':sum('error_type' in x or x.get('http')!=200 for x in items),
                'fallbacks':sum(x.get('status') not in ('success',None) for x in items),
                'cache_hits':sum(x.get('cache_hit') is True for x in items)}
        output={'kind':'ASGI, real local retrieval; stub Gemini; emulated Redis','concurrency':args.concurrency,
            'test_rate_limit_per_minute':runtime.settings.rate_limit_per_minute,
            'wall_seconds':round(wall,3),'throughput_per_second':round(len(rows)/wall,3),
            'process_rss_mb':round(process.memory_info().rss/1048576,1),'cpu_percent_sample':process.cpu_percent(None),
            'gemini_calls':0,'gemini_tokens':None,'phases':summaries,'results':rows}
        output['requests_during_ingestion']=sum(row.get('ingestion_active',False) for row in rows)
        args.output.write_text(json.dumps(output,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in output.items() if k!='results'},indent=2))
    finally:
        for client in clients: await client.aclose()
        await runtime.close()
        if ingestion:
            await asyncio.to_thread(ingestion.wait)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=8);p.add_argument('--concurrency',type=int,default=2)
    p.add_argument('--ingest',action='store_true',help='Run an isolated PDF extraction while requests execute')
    asyncio.run(main(p.parse_args()))
