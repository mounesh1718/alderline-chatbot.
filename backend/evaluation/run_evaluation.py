"""Offline measured retrieval baseline; optional endpoint answers are opt-in."""
import argparse
import asyncio
import hashlib
import json
import logging
from pathlib import Path
import statistics
import time
import uuid

from ingestion.schemas import atomic_json
from rag.config import BACKEND
from rag.pipeline import Runtime
from rag.reliability import Trace,logger
from rag.retrieval import Corpus
from rag.routing import plan_query
from rag.schemas import Message
from rag.validation import select_evidence


def ranking_metrics(ids,gold,k):
    ids=ids[:k]
    matches=set(ids)&set(gold)
    return {'recall':len(matches)/len(gold) if gold else None,
            'precision':len(matches)/len(ids) if ids else 0.,
            'reciprocal_rank':next((1/(i+1) for i,v in enumerate(ids) if v in gold),0.)}


def baseline_gates(measured,tolerance=.05):
    if not 0<=tolerance<1:
        raise ValueError('Relative regression tolerance must be between zero and one.')
    return {name:measured[name]*(1-tolerance) for name in ['recall_at_15','recall_at_4','mrr_at_15'] if measured.get(name) is not None}


async def evaluate(args):
    logger.setLevel(logging.WARNING)
    rows=[json.loads(line) for line in args.dataset.read_text(encoding='utf-8').splitlines()]
    if args.limit:
        rows=rows[:args.limit]
    runtime=Runtime()
    results=[]
    try:
        await runtime.warmup()
        corpus=Corpus(runtime.settings)
        consistency=await runtime.verify_corpus(corpus)
        for row in rows:
            started=time.monotonic()
            result={'question_id':row['question_id'],'question':row['question'],'category':row['category'],
                    'reference':row.get('expected_answer'),'source_review_required':row.get('source_review_required',False)}
            history=[Message(**v) for v in row.get('history',[])]
            plan=plan_query(row['question'],history)
            try:
                if plan.requires_retrieval:
                    trace=Trace(row['question_id'],'offline-evaluation',time.monotonic()+runtime.settings.total_request_timeout_seconds)
                    batch,paths=await runtime.retrieval.search(plan,corpus,trace)
                    ranked,pairs,degraded=await runtime.retrieval.rerank(plan.search_query,batch.results,trace)
                    evidence=select_evidence(plan,ranked,runtime.settings,degraded)
                    selected=evidence.selected_chunks
                    gold=row['expected_chunk_ids']
                    result.update(retrieval_status=batch.status,selected_ids=[p.chunk_id for p in selected],
                        retrieved_contexts=[p.text for p in selected],
                        fused_ids=[p.chunk_id for p in batch.results],
                        fused_metrics=ranking_metrics([p.chunk_id for p in batch.results],gold,runtime.settings.rrf_top_k),
                        selected_metrics=ranking_metrics([p.chunk_id for p in selected],gold,runtime.settings.final_top_k),
                        reranking_degraded=degraded)
                    if args.generate:
                        debug={}
                        output=await runtime.run(row['question'],uuid.uuid4().hex,'evaluation:'+row['question_id'],uuid.uuid4().hex,debug)
                        result.update(answer=output.answer,answer_status=output.status,generation_trace=debug.get('trace'),
                            response_validation=debug.get('response_validation'),
                            token_usage=(debug.get('trace') or {}).get('token_usage'))
                else:
                    expected=row.get('expected_status')
                    actual='success' if plan.route in ['greeting','demo_refund'] else plan.route
                    result.update(route=plan.route,routing_passed=actual==expected)
            except Exception as error:
                result['error_type']=type(error).__name__
            result['latency_ms']=round((time.monotonic()-started)*1000,2)
            results.append(result)
            if args.generate and args.pause:
                await asyncio.sleep(args.pause)
        factual=[r for r in results if 'selected_metrics' in r]
        latencies=sorted(r['latency_ms'] for r in results)
        summary={'questions':len(results),'factual_questions_measured':len(factual),
            'dataset_sha256':hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
            'corpus_fingerprint':corpus.fingerprint,
            'routing_checks_passed':sum(r.get('routing_passed') is True for r in results),
            'errors':sum('error_type' in r for r in results),'corpus_consistency':consistency,
            'recall_at_15':statistics.mean(r['fused_metrics']['recall'] for r in factual) if factual else None,
            'recall_at_4':statistics.mean(r['selected_metrics']['recall'] for r in factual) if factual else None,
            'precision_at_4':statistics.mean(r['selected_metrics']['precision'] for r in factual) if factual else None,
            'mrr_at_15':statistics.mean(r['fused_metrics']['reciprocal_rank'] for r in factual) if factual else None,
            'average_latency_ms':statistics.mean(latencies) if latencies else None,
            'p95_latency_ms':latencies[max(0,int(len(latencies)*.95+.999)-1)] if latencies else None,
            'generated_answers':args.generate,
            'quality_metrics':{'faithfulness':None,'answer_relevancy':None,'answer_correctness':None,
                               'unsupported_claim_rate':None,'fallback_accuracy':None,'citation_accuracy':None},
            'limitations':['Gold chunk IDs are source-identification targets, not an exhaustive relevance annotation.',
                          'OCR-derived references require manual review; no universal score threshold was invented.',
                          'Answer quality metrics require separately executed generation and Ragas evaluation.']}
        atomic_json(args.output,{'summary':summary,'results':results})
        print(json.dumps(summary,indent=2))
        if args.baseline:
            atomic_json(args.baseline,{'measured':summary,'thresholds':baseline_gates(summary,args.relative_tolerance),
                'relative_tolerance':args.relative_tolerance,'note':'Relative regression gates from this measured source-ID baseline; not universal relevance-score cutoffs.'})
        if args.check_baseline:
            reference=json.loads(args.check_baseline.read_text(encoding='utf-8'))
            old=reference['measured']
            if old.get('dataset_sha256') and old['dataset_sha256']!=summary['dataset_sha256']:
                raise ValueError('Dataset changed; measure and review a new baseline instead of comparing incompatible runs.')
            gates=reference.get('thresholds') or baseline_gates(old,args.relative_tolerance)
            checks={name:summary.get(name) is not None and summary[name]>=minimum for name,minimum in gates.items()}
            atomic_json(args.output.with_name('regression_gates.json'),{'thresholds':gates,'checks':checks,'passed':all(checks.values()) and not summary['errors']})
            if not all(checks.values()) or summary['errors']:
                raise SystemExit('Measured retrieval quality regressed below the configured baseline gates.')
    finally:
        await runtime.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=BACKEND/'evaluation/evaluation_dataset.jsonl')
    parser.add_argument('--output',type=Path,default=BACKEND/'data/evaluation_results.json')
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--check-baseline',type=Path)
    parser.add_argument('--relative-tolerance',type=float,default=.05)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--generate',action='store_true',help='Opt in to Gemini generation; consumes the existing API quota.')
    parser.add_argument('--pause',type=float,default=5,help='Seconds between opt-in generated answers.')
    asyncio.run(evaluate(parser.parse_args()))


if __name__=='__main__':main()
