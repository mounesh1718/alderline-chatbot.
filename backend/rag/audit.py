"""Explicit local audit. Full evidence is written only to ignored local artifacts."""
import argparse
import asyncio
import json
from pathlib import Path
import time
import uuid

from ingestion.schemas import atomic_json
from rag.pipeline import Runtime
from rag.reliability import Trace
from rag.retrieval import Corpus
from rag.routing import plan_query
from rag.validation import select_evidence


async def run(args):
    runtime=Runtime()
    report={}
    try:
        await runtime.warmup()
        corpus=Corpus(runtime.settings)
        report['corpus']={'active_ids':len(corpus.ids),'documents':list(corpus.manifests),
                          'revision':corpus.revision,'consistency':await runtime.verify_corpus(corpus)}
        report['question']=args.question
        trace=Trace(uuid.uuid4().hex,'offline-audit',time.monotonic()+runtime.settings.total_request_timeout_seconds)
        plan=plan_query(args.question,[])
        batch,paths=await runtime.retrieval.search(plan,corpus,trace)
        report['retrieval_paths']=[p.model_dump() if hasattr(p,'model_dump') else {'error_type':type(p).__name__} for p in paths]
        report['rrf']=[p.model_dump() for p in batch.results]
        ranked,pairs,degraded=await runtime.retrieval.rerank(plan.search_query,batch.results,trace)
        report['cross_encoder']=pairs
        report['reranked']=[p.model_dump() for p in ranked]
        report['evidence']=select_evidence(plan,ranked,runtime.settings,degraded).model_dump()
        if args.generate:
            debug={}
            response=await runtime.run(args.question,uuid.uuid4().hex,'offline-audit',uuid.uuid4().hex,debug)
            report['endpoint_contract']=response.model_dump()
            report['generation_audit']=debug
        report['retrieval_trace']=trace.summary()
        report['redis_available']=runtime.state.available
        await runtime.state.safe(lambda:runtime.state.redis.ping())
        report['redis_available']=runtime.state.available
        report['status']='completed'
    except Exception as error:
        report['status']='failed'
        report['error_type']=type(error).__name__
    finally:
        await runtime.close()
    atomic_json(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k in ['status','error_type','corpus','endpoint_contract','redis_available']},indent=2))
    print('Full local audit:',args.output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question',default='My Final Sale glasses arrived broken. Does reporting after 36 hours qualify for expedited review, and who pays for pickup?')
    parser.add_argument('--generate',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('data/query_audit.json'))
    asyncio.run(run(parser.parse_args()))


if __name__=='__main__':
    main()
