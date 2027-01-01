import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import pytest
from config.ingestion_config import Settings
from ingestion.schemas import Block,Document,Page


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path)


@pytest.fixture
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5',local_files_only=True)


def make_document(text,heading='Return rules',page_number=1):
    block=Block(block_id='P001_B001',block_type='paragraph',heading=heading,text=text,
                reading_order=1,bounding_box=[10.,100.,500.,200.])
    return Document(document_id='test-policy',document_name='policy.pdf',document_type='store_policy',
        document_version='v1',file_hash='a'*64,total_pages=1,
        pages=[Page(page_number=page_number,extraction_method='native',blocks=[block])])
