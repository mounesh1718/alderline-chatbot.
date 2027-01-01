"""Static, nonsensitive provider compatibility probe; never prints credentials."""
import asyncio
import json
from pathlib import Path

from google.genai import types
from rag.config import Settings
from rag.generation import Generation,api_schema
from rag.schemas import Draft
from ingestion.schemas import atomic_json


async def main():
    settings=Settings.from_env()
    service=Generation(settings)
    report={'model':settings.gemini_model}
    try:
        response=await service.client.aio.models.generate_content(model=settings.gemini_model,contents='Say hello in the requested schema. No policy claims.',
            config=types.GenerateContentConfig(response_mime_type='application/json',response_schema=api_schema(Draft),max_output_tokens=500))
        report.update(status='success',finish_reason=str(response.candidates[0].finish_reason),
                      usage=response.usage_metadata.model_dump(exclude_none=True) if response.usage_metadata else None)
    except Exception as error:
        message=str(getattr(error,'message',''))
        if settings.gemini_api_key:
            message=message.replace(settings.gemini_api_key,'[REDACTED]')
        report.update(status='failed',error_type=type(error).__name__,http_code=getattr(error,'code',None),message=message[:1800])
    finally:
        await service.close()
    atomic_json(Path('data/provider_probe.json'),report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    asyncio.run(main())
