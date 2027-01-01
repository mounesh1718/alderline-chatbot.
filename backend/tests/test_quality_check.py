import pymupdf

from ingestion.extract_pdf import extract_document
from ingestion.quality_check import check_extraction


def test_native_text_quality_detects_missing_numbers(tmp_path,settings):
    path=tmp_path/'policy.pdf'
    with pymupdf.open() as pdf:
        page=pdf.new_page()
        page.insert_text((40,80),'Eligible return period is 14 calendar days.',fontsize=12)
        pdf.save(path)
    document=extract_document(path,settings)
    assert not check_extraction(path,document)['review_required']
    for page in document.pages:
        for block in page.blocks:
            block.text=block.text.replace('14','')
    report=check_extraction(path,document)
    assert report['review_required']
    assert report['pages'][0]['missing_numbers'] == 1


def test_ocr_is_never_marked_as_proven(tmp_path,settings):
    path=tmp_path/'policy.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40,80),'Eligible return period is 14 calendar days.',fontsize=12)
        pdf.save(path)
    document=extract_document(path,settings)
    document.pages[0].extraction_method='ocr'
    result=check_extraction(path,document)
    assert result['review_required'] and result['pages'][0]['missing_numbers'] is None
