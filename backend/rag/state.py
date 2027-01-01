"""Redis state/history/cache with actual TTLs; safe stateless degradation."""
import asyncio
from collections import OrderedDict
import json
import time
from redis.asyncio import Redis
from rag.schemas import Message,ExecutionState


class StateStore:
    def __init__(self,settings,client=None):
        self.settings=settings
        self.redis=client or Redis.from_url(settings.redis_url,decode_responses=True,
            socket_timeout=settings.redis_timeout_seconds,socket_connect_timeout=settings.redis_timeout_seconds)
        self.available=True
        self.local_limits=OrderedDict()
        self.lock=asyncio.Lock()
        self.retry_at=0.

    async def safe(self,operation,default=None):
        if time.monotonic()<self.retry_at:
            return default
        try:
            result=await operation()
            self.available=True
            return result
        except Exception:
            self.available=False
            self.retry_at=time.monotonic()+10
            return default

    async def state(self,trace,stage):
        async def update():
            key=f'rag:request:{trace.request_id}'
            snapshot=ExecutionState(request_id=trace.request_id,session_ref=trace.session_ref,status=trace.status,
                current_step=stage,steps=dict(trace.steps),retrieved_chunk_ids=list(trace.selected_ids),
                retry_count=trace.retry_count,elapsed_ms=round((time.monotonic()-trace.started)*1000,2))
            async with self.redis.pipeline(transaction=True) as pipe:
                mapping={'request_id':snapshot.request_id,'session_ref':snapshot.session_ref,'status':snapshot.status,
                    'current_step':snapshot.current_step,'step:'+stage:snapshot.steps[stage],
                    'elapsed_ms':str(snapshot.elapsed_ms),'retrieved_chunk_ids':json.dumps(snapshot.retrieved_chunk_ids),
                    'retry_count':str(snapshot.retry_count)}
                if stage=='validation':
                    mapping.update({'step:'+name:value for name,value in snapshot.steps.items()})
                pipe.hset(key,mapping=mapping)
                pipe.expire(key,self.settings.request_state_ttl)
                await pipe.execute()
        await self.safe(update)

    async def snapshot(self,request_id):
        raw=await self.safe(lambda:self.redis.hgetall(f'rag:request:{request_id}'))
        if not raw:
            return None
        return ExecutionState(request_id=raw['request_id'],session_ref=raw['session_ref'],status=raw['status'],
            current_step=raw['current_step'],steps={key[5:]:value for key,value in raw.items() if key.startswith('step:')},
            retrieved_chunk_ids=json.loads(raw['retrieved_chunk_ids']),retry_count=int(raw['retry_count']),elapsed_ms=float(raw['elapsed_ms']))

    async def history(self,owner):
        value=await self.safe(lambda:self.redis.get(f'rag:history:{owner}'))
        if not value:
            return []
        try:
            return [Message.model_validate(v) for v in json.loads(value)]
        except Exception:
            return []

    async def summary(self,owner):
        value=await self.safe(lambda:self.redis.get(f'rag:summary:{owner}'))
        return value if isinstance(value,str) else None

    async def append(self,owner,question,answer):
        # Lua atomically appends a full turn and bounds the stored history.
        script="""local a=cjson.decode(redis.call('GET',KEYS[1]) or '[]')
        local b=cjson.decode(ARGV[1]); for _,v in ipairs(b) do table.insert(a,v) end
        while #a>tonumber(ARGV[2]) do
          local old=table.remove(a,1)
          if old.role=='user' and #old.content<=1200 and string.match(old.content,'%u%u%u%-[%w]') then
            redis.call('SET',KEYS[2],old.content,'EX',ARGV[3])
          end
        end
        redis.call('SET',KEYS[1],cjson.encode(a),'EX',ARGV[3]); return #a"""
        await self.safe(lambda:self.redis.eval(script,2,f'rag:history:{owner}',f'rag:summary:{owner}',json.dumps([
            {'role':'user','content':question},{'role':'assistant','content':answer}]),self.settings.max_history_turns*2,self.settings.session_history_ttl))

    async def cache_get(self,key):
        value=await self.safe(lambda:self.redis.get('rag:cache:'+key))
        try:
            return json.loads(value) if value else None
        except (ValueError,TypeError):
            return None

    async def cache_set(self,key,value):
        return bool(await self.safe(lambda:self.redis.set('rag:cache:'+key,json.dumps(value),ex=self.settings.retrieval_cache_ttl),default=False))

    async def rate_allowed(self,actor):
        script="""local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],60) end; return n"""
        count=await self.safe(lambda:self.redis.eval(script,1,'rag:limit:'+actor))
        if count is not None:
            return count<=self.settings.rate_limit_per_minute
        # Single-worker fallback; no conversation or sensitive customer data here.
        async with self.lock:
            now=time.monotonic()
            count,start=self.local_limits.get(actor,(0,now))
            if now-start>60:
                count,start=0,now
            self.local_limits[actor]=(count+1,start)
            self.local_limits.move_to_end(actor)
            while len(self.local_limits)>5000:
                self.local_limits.popitem(last=False)
            return count<self.settings.rate_limit_per_minute

    async def close(self):
        await self.redis.aclose()
