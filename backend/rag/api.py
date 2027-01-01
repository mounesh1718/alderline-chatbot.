"""Server-issued anonymous sessions; real customer authentication is not invented."""
import asyncio
import hashlib
import hmac
import os
import secrets
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter,HTTPException,Request,Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from rag.pipeline import Runtime
from rag.schemas import ChatInput,ChatOutput

router=APIRouter()
SECRET=os.getenv('RAG_SESSION_SECRET','').encode() or secrets.token_bytes(32)
COOKIE='alderline_session'


@router.post('/api/documents/{slot}')
async def upload_document(slot: str, request: Request):
    # This is a local administration operation, not an anonymous public API.
    origin = request.headers.get('origin')
    if not request.client or request.client.host not in ('127.0.0.1', '::1'):
        raise HTTPException(403, 'PDF upload is available only on this computer.')
    if origin not in ('http://localhost:5173', 'http://127.0.0.1:5173'):
        raise HTTPException(403, 'PDF upload is available only from the local application.')
    if slot not in ('policy', 'product'):
        raise HTTPException(404, 'Choose a policy or product document.')
    if request.headers.get('content-type', '').split(';')[0] != 'application/pdf':
        raise HTTPException(415, 'Please choose a PDF file.')
    data = bytearray()
    async for part in request.stream():
        data.extend(part)
        if len(data) > 20 * 1024 * 1024:
            raise HTTPException(413, 'PDF must be 20 MB or smaller.')
    if not data.startswith(b'%PDF-'):
        raise HTTPException(400, 'Please choose a valid PDF file.')
    from ingestion.upload import replace_pdf
    try:
        return await asyncio.to_thread(replace_pdf, slot, bytes(data))
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(503, str(error)) from error


@router.get('/api/health')
async def health(request:Request):
    runtime=get_runtime(request)
    async def probe(call):
        try:
            async with asyncio.timeout(4):
                return bool(await call())
        except Exception:
            return False
    redis_ok,search_ok=await asyncio.gather(probe(runtime.state.redis.ping),probe(runtime.retrieval.es.ping))
    # Provider authentication requires a real API request; presence alone is
    # not presented as an authentication check.
    models_ok=bool(runtime.retrieval.embedder and runtime.retrieval.reranker and runtime.retrieval.chroma)
    return {'status':'ready' if redis_ok and search_ok and models_ok and runtime.generation.client else 'degraded',
            'redis':'reachable' if redis_ok else 'unreachable',
            'elasticsearch':'reachable' if search_ok else 'unreachable',
            'local_models':'loaded' if models_ok else 'unavailable',
            'gemini':'configured_unverified' if runtime.generation.client else 'not_configured'}


def signed_session(sid):
    return sid+'.'+hmac.new(SECRET,sid.encode(),hashlib.sha256).hexdigest()


def identity(request,body):
    if request.headers.get('authorization'):
        # No existing trusted identity provider exists. Never interpret an unverified bearer token.
        raise HTTPException(401,'Please use a verified sign-in session for customer-specific requests.')
    cookie=request.cookies.get(COOKIE)
    sid=None
    if cookie:
        candidate=cookie.split('.')[0]
        if len(candidate)==32 and hmac.compare_digest(cookie,signed_session(candidate)):
            sid=candidate
        elif body.session_id:
            raise HTTPException(401,'Your session has expired. Please refresh and try again.')
    if body.session_id and body.session_id!=sid:
        raise HTTPException(403,'This conversation session is not available.')
    sid=sid or uuid.uuid4().hex
    owner='anonymous:'+hashlib.sha256(signed_session(sid).encode()).hexdigest()+':'+sid
    return sid,owner


def get_runtime(request):
    if not hasattr(request.app.state,'rag_runtime'):
        request.app.state.rag_runtime=Runtime()
    return request.app.state.rag_runtime


@router.post('/api/chat',response_model=ChatOutput)
async def chat(body:ChatInput,request:Request,response:Response):
    runtime=get_runtime(request)
    origin=request.headers.get('origin')
    if origin and origin not in runtime.settings.allowed_origins:
        raise HTTPException(403,'This request origin is not permitted.')
    sid,owner=identity(request,body)
    ip=request.client.host if request.client else 'unknown'
    ip_ref=hmac.new(SECRET,ip.encode(),hashlib.sha256).hexdigest()
    if not await runtime.state.rate_allowed(ip_ref) or not await runtime.state.rate_allowed(owner):
        raise HTTPException(429,'Too many requests. Please wait a minute and try again.',headers={'Retry-After':'60'})
    response.set_cookie(COOKIE,signed_session(sid),httponly=True,samesite='lax',secure=request.url.scheme=='https',max_age=runtime.settings.session_history_ttl)
    response.headers['Cache-Control']='no-store'
    identifier=getattr(request.state,'request_id',None) or uuid.uuid4().hex
    return await runtime.run(body.message,sid,owner,identifier)


class RequestBoundary:
    """ASGI body limit before JSON parsing; errors contain no request payload."""
    def __init__(self,app,max_bytes=16384):
        self.app,self.max_bytes=app,max_bytes

    async def __call__(self,scope,receive,send):
        if scope['type']!='http' or scope.get('path')!='/api/chat':
            return await self.app(scope,receive,send)
        identifier=uuid.uuid4().hex
        scope.setdefault('state',{})['request_id']=identifier
        content=bytearray()
        while True:
            event=await receive()
            if event['type']=='http.disconnect':
                return
            content.extend(event.get('body',b''))
            if len(content)>self.max_bytes:
                await JSONResponse({'request_id':identifier,'detail':'Please shorten your request.'},status_code=413)(scope,receive,send)
                return
            if not event.get('more_body',False):
                break
        delivered=False
        async def bounded_receive():
            nonlocal delivered
            if not delivered:
                delivered=True
                return {'type':'http.request','body':bytes(content),'more_body':False}
            return await receive()
        await self.app(scope,bounded_receive,send)


def install(app):
    app.include_router(router)
    app.add_middleware(RequestBoundary)
    @app.exception_handler(HTTPException)
    async def denied(request,error):
        if request.url.path!='/api/chat':
            from fastapi.exception_handlers import http_exception_handler
            return await http_exception_handler(request,error)
        codes={401:'AUTHENTICATION_REQUIRED',403:'SESSION_OR_ORIGIN_DENIED',429:'RATE_LIMIT_EXCEEDED'}
        return JSONResponse({'request_id':getattr(request.state,'request_id',None),'status':'failed',
            'error_code':codes.get(error.status_code,'REQUEST_FAILED'),'detail':error.detail},
            status_code=error.status_code,headers=error.headers)
    @app.exception_handler(Exception)
    async def unexpected(request,error):
        from rag.pipeline import UNAVAILABLE
        from rag.reliability import logger
        import json
        identifier=getattr(request.state,'request_id',None)
        logger.error(json.dumps({'request_id':identifier,'stage':'request_boundary','error_type':type(error).__name__}))
        return JSONResponse({'request_id':identifier,'detail':UNAVAILABLE},status_code=503)
    @app.exception_handler(RequestValidationError)
    async def invalid(request,error):
        if request.url.path!='/api/chat':
            from fastapi.exception_handlers import request_validation_exception_handler
            return await request_validation_exception_handler(request,error)
        too_long=any(item.get('type')=='string_too_long' for item in error.errors())
        detail='Please shorten your question and try again.' if too_long else 'Please send a nonempty question and a valid conversation session.'
        return JSONResponse({'request_id':getattr(request.state,'request_id',None),'status':'failed',
            'error_code':'INPUT_LIMIT_EXCEEDED' if too_long else 'INVALID_REQUEST','detail':detail},status_code=422)

    previous_lifespan=app.router.lifespan_context
    @asynccontextmanager
    async def lifespan(application):
        async with previous_lifespan(application):
            runtime=get_runtime(type('Bootstrap',(),{'app':application})())
            try:
                try:
                    async with asyncio.timeout(60):
                        application.state.rag_ready=bool(await runtime.warmup())
                except TimeoutError:
                    application.state.rag_ready=False
                yield
            finally:
                await runtime.close()
    app.router.lifespan_context=lifespan
