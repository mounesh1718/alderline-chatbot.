"""Real HTTP contract checks using public, fictional test questions only."""
import http.cookiejar
import json
from pathlib import Path
import time
import urllib.request
import re
import redis
from rag.config import Settings


def main():
    try:
        client=redis.Redis.from_url(Settings.from_env().redis_url,socket_connect_timeout=1,socket_timeout=1)
        redis_available=bool(client.ping());client.close()
    except Exception:
        redis_available=False
    opener=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    cases=[
        ('My Final Sale glasses arrived broken. Does reporting after 36 hours qualify for expedited review, and who pays for pickup?',['72','approv']),
        ('I paid cash on delivery. How do I receive an approved refund?',['UPI','bank']),
        ('How long do you keep ordinary return inspection photos?',['180','clos']),
        ('Does Alderline offer refunds in cryptocurrency?',[]),
        ('What is Python?',[]),
        ('Which shade and adapter fit LMP-D2 revision R2?',['SHA-S2','PWR-12C']),
        ('What about its warranty?',[]),
    ]
    results=[];sid=None
    for question,facts in cases:
        payload={'message':question}
        if sid:payload['session_id']=sid
        started=time.monotonic()
        request=urllib.request.Request('http://127.0.0.1:8000/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        try:
            with opener.open(request,timeout=40) as response:
                body=json.load(response)
                sid=body.get('session_id',sid)
                result={'question':question,'http_status':response.status,'response':body,
                        'required_facts_present':all(f.lower() in body.get('answer','').lower() for f in facts) if facts else None}
                expected=['success']
                if 'cryptocurrency' in question:expected=['insufficient_evidence']
                if 'Python' in question:expected=['out_of_scope']
                if question.startswith('What about'):
                    expected=['success','partially_answered','clarification_required'] if redis_available else ['clarification_required']
                result.update(expected_status=expected,redis_available=redis_available,
                    status_check_passed=body.get('status') in expected,
                    no_internal_ids=not bool(re.search(r'\[S\d+\]|rrf_score|cosine_distance',body.get('answer',''))))
                result['passed']=result['status_check_passed'] and result['no_internal_ids'] and result['required_facts_present'] is not False
        except Exception as error:
            result={'question':question,'error_type':type(error).__name__}
        result['latency_ms']=round((time.monotonic()-started)*1000,2)
        results.append(result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        time.sleep(5)
    path=Path('data/endpoint_verification.json')
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
