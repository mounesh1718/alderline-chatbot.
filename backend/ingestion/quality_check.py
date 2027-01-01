"""Compare native PDF text with extracted blocks; flag OCR for review."""
from collections import Counter
import re

import pymupdf


def check_extraction(source, document):
    pages=[]
    with pymupdf.open(source) as pdf:
        if len(pdf)!=document.total_pages:
            raise ValueError('PDF and extracted page counts differ.')
        for page in document.pages:
            result={'page':page.page_number,'method':page.extraction_method}
            if page.extraction_method!='native':
                result.update(status='manual_review_required',missing_words=None,missing_numbers=None)
            else:
                original=pdf[page.page_number-1].get_text()
                extracted='\n'.join(block.text for block in page.blocks)
                word=lambda value:Counter(re.findall(r'\w+',value.lower()))
                number=lambda value:Counter(re.findall(r'\d+(?:[.,]\d+)*',value))
                missing_words=sum((word(original)-word(extracted)).values())
                missing_numbers=sum((number(original)-number(extracted)).values())
                result.update(status='review_required' if missing_words or missing_numbers else 'checked',
                              missing_words=missing_words,missing_numbers=missing_numbers)
            pages.append(result)
    return {'pages':pages,'review_required':any(p['status']!='checked' for p in pages)}
