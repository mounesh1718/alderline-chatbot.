"""Native layout extraction with table deduplication and automatic OCR fallback."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import statistics

import pymupdf

from ingestion.schemas import Block, Document, Page, digest
from ingestion.text_cleaner import clean, mark_repeated_layout, markdown_table

CODE = re.compile(r'^[A-Z]{2,8}-\d{2,4}[A-Z]?$')


def extraction_recipe(settings):
    return digest(''.join((Path(__file__).parent/name).read_text(encoding='utf-8')
        for name in ['extract_pdf.py','ocr_processor.py','text_cleaner.py'])+str(settings.dpi)+settings.ocr_language+str(settings.ocr_confidence))[:12]


def text_quality(text):
    visible = [c for c in text if not c.isspace()]
    return len(visible)>=30 and sum(c=='\ufffd' or ord(c)<32 for c in visible)/max(1,len(visible))<.02


def coverage(box, other):
    rect, region = pymupdf.Rect(box), pymupdf.Rect(other)
    return (rect & region).get_area()/max(rect.get_area(),1)


def extract_document(path: Path, settings):
    import pdfplumber
    from ingestion.ocr_processor import ocr_region
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    doc_id = re.sub(r'[^a-z0-9]+','-',path.stem.lower()).strip('-')
    doc_type = 'product_catalog' if 'catalog' in path.stem.lower() else 'store_policy'
    pages, sizes, raw_records = [], [], []
    version = None
    with pymupdf.open(path) as pdf, pdfplumber.open(path) as tables_pdf:
        if pdf.needs_pass or not len(pdf):
            raise ValueError(f'{path.name}: encrypted or empty PDF.')
        for number,page in enumerate(pdf,1):
            records, warnings = [], []
            native = page.get_text('dict', sort=True)
            tables = tables_pdf.pages[number-1].find_tables()
            table_boxes = [tuple(t.bbox) for t in tables]
            for table in tables:
                raw_rows=table.extract()
                if raw_rows and len(raw_rows[0])==1:
                    # Horizontal-rule tables have no vertical borders. Infer
                    # separators from header gaps, within the detected table only.
                    plumber_page=tables_pdf.pages[number-1]
                    header_words=sorted(plumber_page.crop(table.rows[0].bbox).extract_words(),key=lambda w:w['x0'])
                    starts=[]
                    previous=None
                    for word in header_words:
                        if previous is None or word['x0']-previous['x1']>15:
                            starts.append(word['x0'])
                        previous=word
                    if len(starts)>1:
                        explicit=[table.bbox[0],*[x-3 for x in starts[1:]],table.bbox[2]]
                        inferred=plumber_page.crop(table.bbox).extract_table({'vertical_strategy':'explicit',
                            'explicit_vertical_lines':explicit,'horizontal_strategy':'lines'})
                        if inferred and len(inferred[0])==len(starts):
                            raw_rows=inferred
                        else:
                            warnings.append('Native table columns could not be reliably reconstructed; manual review required.')
                rows = [[clean(str(v)) if v is not None else '' for v in row] for row in raw_rows]
                if not rows or not rows[0]:
                    raise ValueError(f'Page {number}: empty detected table.')
                records.append({'kind':'table','bbox':list(table.bbox),'text':markdown_table(rows[0],rows[1:]),
                                'columns':rows[0],'rows':rows[1:]})
            for block in native['blocks']:
                for line in block.get('lines',[]):
                    if any(coverage(line['bbox'],box)>.5 for box in table_boxes):
                        continue
                    spans = line['spans']
                    text = clean(''.join(span['text'] for span in spans))
                    if text:
                        records.append({'text':text,'bbox':list(line['bbox']), 'size':max(s['size'] for s in spans),
                                        'bold':any(s['flags'] & 16 for s in spans), 'kind':'paragraph'})
            native_text = page.get_text()
            confidence, method = None, 'native'
            if not text_quality(native_text):
                records,confidence,ocr_warnings = ocr_region(page,page.rect,settings)
                warnings.extend(ocr_warnings)
                method='ocr'
            else:
                # OCR image regions without an existing selectable-text layer.
                for image in page.get_image_info():
                    rect = pymupdf.Rect(image['bbox']) & page.rect
                    if rect.get_area()<page.rect.get_area()*.02:
                        continue
                    text_area = sum((pymupdf.Rect(r['bbox']) & rect).get_area() for r in records)
                    if text_area/rect.get_area() > .1:
                        continue
                    extra,score,ocr_warnings = ocr_region(page,rect,settings)
                    extra = [r for r in extra if not any(coverage(r['bbox'],old['bbox'])>.5 and r['text']==old['text'] for old in records)]
                    records.extend(extra)
                    method='hybrid'
                    confidence=score if confidence is None else min(score,confidence)
                    warnings.extend(ocr_warnings)
            records.sort(key=lambda r:(round(r['bbox'][1]/4),r['bbox'][0]))
            raw_records.append(records)
            sizes.append((page.rect.width,page.rect.height))
            pages.append(Page(page_number=number,extraction_method=method,ocr_confidence=confidence,blocks=[],warnings=warnings))
            match = re.search(r'\b[Vv](\d+(?:\.\d+)+)', native_text)
            if match:
                version = 'v'+match.group(1)
    heading,subheading = None,None
    for page,records in zip(pages,raw_records):
        body_sizes=[r['size'] for r in records if 'size' in r and len(r['text'])>70]
        body_size=statistics.median(body_sizes) if body_sizes else 10.5
        pending_code=None
        for index,record in enumerate(records):
            text=record['text']
            is_code=bool(CODE.fullmatch(text))
            inline_code=re.match(r'^([A-Z]{2,8}-\d{2,4}[A-Z]?)\s+(.{3,100})$',text)
            # Coded section labels supply stronger evidence than font size alone.
            after_code=index>0 and bool(CODE.fullmatch(records[index-1]['text']))
            typographic=(record.get('bold',False) and record.get('size',0)>body_size*1.1 and len(text)<110 and not re.search(r'[.!?]$',text))
            kind=record['kind']
            main_title=record.get('size',(record['bbox'][3]-record['bbox'][1])*1.4)>body_size*1.5
            if inline_code and not re.search(r'[.!?]$',text):
                if heading and not main_title:
                    subheading=text
                else:
                    heading,subheading=text,None
                kind='heading'
            elif is_code:
                pending_code=text
                kind='heading'
            elif after_code or typographic:
                title=f'{pending_code} {text}' if pending_code else text
                if after_code and heading and not main_title:
                    subheading=title
                else:
                    heading,subheading=title,None
                pending_code=None
                kind='heading'
            elif re.match(r'^(?:[•\u2022*-]|\d+[.)])\s',text):
                kind='list'
            page.blocks.append(Block(block_id=f'P{page.page_number:03d}_B{index+1:04d}',block_type=kind,
                heading=heading,subheading=subheading,text=text,reading_order=index+1,
                bounding_box=[float(v) for v in record['bbox']],columns=record.get('columns'),rows=record.get('rows'),
                ocr_confidence=record.get('confidence'),warnings=(['Low-confidence OCR text; manual review required.'] if record.get('confidence',100)<settings.ocr_confidence else [])))
    mark_repeated_layout(pages,sizes)
    return Document(document_id=doc_id,document_name=path.name,document_type=doc_type,
                    document_version=version,file_hash=file_hash,processing_version=extraction_recipe(settings),total_pages=len(pages),pages=pages)
