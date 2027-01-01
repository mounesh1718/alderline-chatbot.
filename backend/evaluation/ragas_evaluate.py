"""Run with .venv-evaluation only. Explicit Gemini judge; no default provider."""
import argparse
import asyncio
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
import sys

# Ragas 0.2 imports nest_asyncio, whose Python-task patch is incompatible with
# Python 3.14 timeouts. This standalone CLI never nests event loops.
if sys.version_info >= (3,14):
    import nest_asyncio
    nest_asyncio.apply=lambda *args,**kwargs:None
os.environ.setdefault('RAGAS_DO_NOT_TRACK','true')

from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_core.outputs import Generation,LLMResult
from ragas import EvaluationDataset,SingleTurnSample,evaluate
from ragas.llms.base import BaseRagasLLM
from ragas.metrics import Faithfulness,LLMContextPrecisionWithReference,LLMContextRecall,FactualCorrectness
from ragas.run_config import RunConfig

BACKEND=Path(__file__).resolve().parents[1]
load_dotenv(BACKEND/'.env')


class GeminiJudge(BaseRagasLLM):
    def __init__(self):
        super().__init__(run_config=RunConfig(timeout=30,max_retries=0,max_workers=1))
        key=os.getenv('GEMINI_API_KEY')
        if not key:
            raise ValueError('Configure GEMINI_API_KEY for the explicit Gemini evaluator.')
        self.client=genai.Client(api_key=key,http_options=types.HttpOptions(timeout=20000,retry_options=types.HttpRetryOptions(attempts=1)))
        self.model=os.getenv('GEMINI_MODEL','gemini-3.5-flash-lite')
        self.usage=[]
        self.calls=0
        self.next_call=0.

    def is_finished(self,response):
        return all(g.generation_info.get('finish_reason')=='STOP' for group in response.generations for g in group)

    async def agenerate_text(self,prompt,n=1,temperature=None,stop=None,callbacks=None):
        if n>2:
            raise ValueError('Evaluation completion limit exceeded.')
        text=prompt.to_string()
        counter=await self.client.aio.models.count_tokens(model=self.model,contents=text)
        if counter.total_tokens>3500:
            raise ValueError('Evaluation prompt exceeds its token budget; no text was silently truncated.')
        generations=[]
        for _ in range(n):
            await asyncio.sleep(max(0.,self.next_call-time.monotonic()))
            self.next_call=time.monotonic()+5
            self.calls+=1
            result=await self.client.aio.models.generate_content(model=self.model,contents=text,
                config=types.GenerateContentConfig(max_output_tokens=500,response_mime_type='application/json'))
            finish=str(result.candidates[0].finish_reason).split('.')[-1] if result.candidates else 'MISSING'
            self.usage.append(result.usage_metadata.model_dump(exclude_none=True) if result.usage_metadata else None)
            if finish!='STOP':
                raise ValueError('Evaluation response did not finish; metric remains unverified.')
            generations.append(Generation(text=result.text,generation_info={'finish_reason':finish}))
        return LLMResult(generations=[generations])

    def generate_text(self,prompt,n=1,temperature=None,stop=None,callbacks=None):
        return asyncio.run(self.agenerate_text(prompt,n,temperature,stop,callbacks))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=BACKEND/'data/evaluation_results.json')
    parser.add_argument('--output',type=Path,default=BACKEND/'data/ragas_results.json')
    parser.add_argument('--limit',type=int,default=1)
    parser.add_argument('--full-metrics',action='store_true',help='Opt in to additional judge calls for context precision/recall and factual correctness.')
    args=parser.parse_args()
    raw=json.loads(args.input.read_text(encoding='utf-8'))
    eligible=[r for r in raw['results'] if r.get('answer_status') in ['success','partially_answered'] and r.get('reference') and r.get('retrieved_contexts')][:args.limit]
    if not eligible:
        raise SystemExit('No successfully generated, source-referenced answers are available. Run opt-in generation first; failed answers cannot be scored.')
    judge=GeminiJudge()
    report={'judge_model':judge.model,'provider':'explicit_google_genai','samples':len(eligible),'status':'not_verified'}
    try:
        samples=EvaluationDataset(samples=[SingleTurnSample(user_input=r['question'],response=r['answer'],
            reference=r['reference'],retrieved_contexts=r['retrieved_contexts']) for r in eligible])
        metrics=[Faithfulness(llm=judge)]
        if args.full_metrics:
            metrics.extend([LLMContextPrecisionWithReference(llm=judge),LLMContextRecall(llm=judge),FactualCorrectness(llm=judge,mode='precision')])
        result=evaluate(samples,metrics=metrics,llm=judge,run_config=judge.run_config,raise_exceptions=False,show_progress=False)
        scores=result.to_pandas().to_dict(orient='records')
        # JSON null represents failed/unknown metrics, never a fabricated zero.
        def safe(value):
            if isinstance(value,float) and not math.isfinite(value):return None
            if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
            if isinstance(value,list):return [safe(v) for v in value]
            return value
        clean=safe(scores)
        complete=all(isinstance(row.get(metric.name),(int,float)) for row in clean for metric in metrics)
        report.update(status='executed' if complete else 'not_verified',results=clean)
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__)
    finally:
        report['actual_usage']=judge.usage
        report['judge_calls']=judge.calls
        judge.client.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print(json.dumps({'status':report['status'],'samples':report['samples'],'judge_calls':judge.calls,'output':str(args.output)},indent=2))


if __name__=='__main__':main()
