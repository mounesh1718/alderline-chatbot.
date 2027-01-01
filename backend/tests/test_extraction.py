import json
import os
from pathlib import Path

import pymupdf
import pytest

from ingestion.extract_pdf import extract_document,text_quality
from ingestion.schemas import Document
from ingestion.text_cleaner import clean


def test_native_extraction_preserves_business_values(tmp_path,settings):
    path=tmp_path/'policy.pdf'
    with pymupdf.open() as pdf:
        page=pdf.new_page()
        page.insert_text((40,80),'RET-01',fontsize=10)
        page.insert_text((40,105),'Return eligibility',fontsize=20,fontname='hebo')
        page.insert_text((40,140),'14 calendar days. INR 500. SKU FUR-ST32. Except Final Sale.',fontsize=11)
        pdf.save(path)
    document=extract_document(path,settings)
    assert document.total_pages==1
    assert document.pages[0].extraction_method=='native'
    text='\n'.join(b.text for b in document.pages[0].blocks)
    assert '14 calendar days. INR 500. SKU FUR-ST32. Except Final Sale.' in text
    assert any(b.heading=='RET-01 Return eligibility' for b in document.pages[0].blocks)
    assert all(len(b.bounding_box)==4 for b in document.pages[0].blocks)
    assert Document.model_validate_json(document.model_dump_json())==document


def test_cleaning_does_not_rewrite_values():
    assert clean('  INR  4,490\n\n72 hours; SKU ST32-HW-R2  ')== 'INR 4,490\n\n72 hours; SKU ST32-HW-R2'
    assert not text_quality('')
    assert not text_quality('\ufffd'*80)


def test_missing_pdf_fails(settings,tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_document(tmp_path/'missing.pdf',settings)


def test_horizontal_rule_table_preserves_columns(tmp_path,settings):
    path=tmp_path/'table.pdf'
    with pymupdf.open() as pdf:
        page=pdf.new_page()
        page.insert_text((40,80),'Product specifications for eligible merchandise.',fontsize=11)
        page.draw_rect(pymupdf.Rect(40,140,540,220))
        for y in [165,190]:
            page.draw_line((40,y),(540,y))
        for y,cells in [(155,['Product','Window','Conditions']),(180,['FUR-ST32','14 days','Unused']),(210,['PWR-12C','7 days','Unopened'])]:
            for x,text in zip([50,180,320],cells):
                page.insert_text((x,y),text,fontsize=10)
        pdf.save(path)
    document=extract_document(path,settings)
    tables=[b for b in document.pages[0].blocks if b.block_type=='table']
    assert len(tables)==1
    assert tables[0].columns==['Product','Window','Conditions']
    assert tables[0].rows==[['FUR-ST32','14 days','Unused'],['PWR-12C','7 days','Unopened']]
    assert sum('FUR-ST32' in b.text for b in document.pages[0].blocks)==1


def test_scan_and_hybrid_ocr(tmp_path,settings):
    import pytesseract
    command=os.getenv('TESSERACT_CMD')
    if command:
        settings.tesseract_cmd=command
        pytesseract.pytesseract.tesseract_cmd=command
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        pytest.skip('Tesseract binary is not installed.')
    path=tmp_path/'scanned.pdf'
    source=pymupdf.open()
    page=source.new_page(width=600,height=800)
    page.insert_text((40,100),'Damage reports within 72 hours. SKU FUR-ST32.',fontsize=18)
    image=page.get_pixmap(matrix=pymupdf.Matrix(3,3)).tobytes('png')
    with pymupdf.open() as pdf:
        page=pdf.new_page(width=600,height=800)
        page.insert_image(page.rect,stream=image)
        page=pdf.new_page(width=600,height=1000)
        page.insert_text((40,70),'Native header with sufficient selectable information for hybrid testing.',fontsize=11)
        page.insert_image(pymupdf.Rect(0,180,600,980),stream=image)
        pdf.save(path)
    document=extract_document(path,settings)
    assert [p.extraction_method for p in document.pages]==['ocr','hybrid']
    assert all(any('72 hours' in b.text for b in p.blocks) for p in document.pages)
    assert all(0<=b.bounding_box[0]<b.bounding_box[2]<=601 for p in document.pages for b in p.blocks)
    source.close()
