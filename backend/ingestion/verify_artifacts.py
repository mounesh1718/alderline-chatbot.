"""Audit local extraction/chunk artifacts and export real representative records."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import pymupdf
from transformers import AutoTokenizer

from ingestion.schemas import Chunk,Document,atomic_json


def audit(data):
    reports=json.loads((data/'ingestion_report.json').read_text(encoding='utf-8'))
    tokenizer=AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5',local_files_only=True)
    results=[]
    for report in reports:
        if 'extraction_path' not in report or 'chunk_path' not in report:
            results.append({'document':report['document_name'],'status':'NOT VERIFIED','error':report.get('error')})
            continue
        document=Document.model_validate_json(Path(report['extraction_path']).read_text(encoding='utf-8'))
        chunks=[Chunk.model_validate_json(line) for line in Path(report['chunk_path']).read_text(encoding='utf-8').splitlines()]
        ids=[c.chunk_id for c in chunks]
        assert len(ids)==len(set(ids))
        known={b.block_id for p in document.pages for b in p.blocks}
        assert all(set(c.source_block_ids)<=known for c in chunks)
        assert all(c.token_count==len(tokenizer.encode(c.embedding_text))<=500 for c in chunks)
        source=data/'raw'/document.document_name
        numeric=[]
        text_issues=[]
        with pymupdf.open(source) as pdf:
            for page in document.pages:
                if page.extraction_method!='native':
                    continue
                original=Counter(re.findall(r'\d+(?:[.,]\d+)*',pdf[page.page_number-1].get_text()))
                actual=Counter(re.findall(r'\d+(?:[.,]\d+)*','\n'.join(b.text for b in page.blocks)))
                missing=original-actual
                if missing:
                    numeric.append({'page':page.page_number,'missing_numeric_tokens':dict(missing)})
                source_words=Counter(re.findall(r'\w+',pdf[page.page_number-1].get_text()))
                extracted_words=Counter(re.findall(r'\w+','\n'.join(b.text for b in page.blocks)))
                missing_words=source_words-extracted_words
                if missing_words:
                    text_issues.append({'page':page.page_number,'missing_words':dict(missing_words)})
        result={'document':document.document_name,'unique_ids':'PASS','token_limits':'PASS',
                'traceable_blocks':'PASS','native_numeric_preservation':'FAIL' if numeric else 'PASS',
                'numeric_issues':numeric,'ocr_fidelity':'MANUAL REVIEW REQUIRED',
                'native_text_preservation':'FAIL' if text_issues else 'PASS','native_text_issues':text_issues,
                'chunks_by_start_page':dict(Counter(c.page_start for c in chunks))}
        results.append(result)
        atomic_json(data/'samples'/f'{document.document_id}.json',{
            'extracted':{'document_id':document.document_id,'document_name':document.document_name,
                         'document_version':document.document_version,'page':document.pages[0].model_dump()},
            'chunk':chunks[0].model_dump()})
    atomic_json(data/'artifact_audit.json',results)
    print(json.dumps(results,ensure_ascii=False,indent=2))
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('data'))
    audit(parser.parse_args().data_dir)
