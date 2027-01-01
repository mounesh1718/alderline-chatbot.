import re

import pytest
from conftest import make_document
from ingestion.chunk_documents import Chunker
from ingestion.schemas import Page,Block


def test_short_section_whole_and_deterministic(tokenizer,settings):
    document=make_document('Returns take 14 calendar days. Final Sale is excluded.')
    chunker=Chunker(tokenizer,settings)
    first=chunker.chunk(document)
    assert first==chunker.chunk(document)
    assert len(first)==1 and first[0].overlap_tokens==0
    assert first[0].embedding_text.startswith('Return rules\n')
    assert first[0].token_count==len(tokenizer.encode(first[0].embedding_text))


def test_oversized_section_token_limit_overlap_and_no_loss(tokenizer,settings):
    text='\n\n'.join(f'Rule {i}: Return eligible merchandise within 14 calendar days, except approved damaged Final Sale items.' for i in range(140))
    chunks=Chunker(tokenizer,settings).chunk(make_document(text))
    assert len(chunks)>1
    assert all(c.token_count<=500 and c.embedding_text.startswith('Return rules\n') for c in chunks)
    assert any(c.overlap_tokens>0 for c in chunks[1:])
    assert all(c.overlap_tokens<=70 for c in chunks)
    for i in range(140):
        assert any(f'Rule {i}:' in c.chunk_text for c in chunks)


def test_multiple_pages_and_unrelated_section_no_overlap(tokenizer,settings):
    document=make_document('First page condition.')
    block=Block(block_id='P002_B001',block_type='paragraph',heading='Return rules',text='Second page exception.',
                reading_order=1,bounding_box=[10.,100.,500.,200.])
    other=block.model_copy(update={'block_id':'P002_B002','heading':'Privacy','text':'Photos retained for 180 days.','reading_order':2})
    document.pages.append(Page(page_number=2,extraction_method='native',blocks=[block,other]))
    document.total_pages=2
    chunks=Chunker(tokenizer,settings).chunk(document)
    assert len(chunks)==2
    assert (chunks[0].page_start,chunks[0].page_end)==(1,2)
    assert chunks[1].overlap_tokens==0
    assert len({c.chunk_id for c in chunks})==2


def test_large_table_repeats_headers_keeps_rows(tokenizer,settings):
    document=make_document('Product FUR-ST32 specifications.')
    columns=['SKU','Price','Condition']
    rows=[[f'FUR-ST{i}','INR 4,490','Unused eligible merchandise '*12] for i in range(35)]
    from ingestion.text_cleaner import markdown_table
    table=document.pages[0].blocks[0].model_copy(update={'block_id':'P001_B002','block_type':'table','columns':columns,
        'rows':rows,'text':markdown_table(columns,rows),'reading_order':2})
    document.pages[0].blocks.append(table)
    chunks=Chunker(tokenizer,settings).chunk(document)
    tables=[c for c in chunks if c.chunk_type=='table']
    assert len(tables)>1
    assert all(c.chunk_text.startswith('| SKU | Price | Condition |') and c.token_count<=500 for c in tables)
    for row in rows:
        assert sum(row[0]+' |' in c.chunk_text for c in tables)==1


def test_short_section_including_table_stays_whole(tokenizer,settings):
    document=make_document('Product FUR-ST32 specifications.')
    table=document.pages[0].blocks[0].model_copy(update={'block_id':'P001_B002','block_type':'table',
        'columns':['SKU','Price'],'rows':[['FUR-ST32','INR 4490']],
        'text':'| SKU | Price |\n|---|---|\n| FUR-ST32 | INR 4490 |','reading_order':2})
    document.pages[0].blocks.append(table)
    chunks=Chunker(tokenizer,settings).chunk(document)
    assert len(chunks)==1
    assert 'Product FUR-ST32 specifications.' in chunks[0].chunk_text
    assert '| FUR-ST32 | INR 4490 |' in chunks[0].chunk_text
    assert chunks[0].chunk_type=='mixed'
