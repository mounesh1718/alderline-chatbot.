"""Tesseract OCR with PDF-point coordinates and conservative grid reconstruction."""
from collections import defaultdict
import re

from ingestion.text_cleaner import clean, markdown_table


def ocr_region(page, rect, settings):
    import cv2
    import numpy as np
    import pymupdf
    import pytesseract
    from PIL import Image, ImageEnhance, ImageOps
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError('OCR required: install Tesseract and set TESSERACT_CMD; no scan was silently skipped.') from error
    pix = page.get_pixmap(matrix=pymupdf.Matrix(settings.dpi / 72, settings.dpi / 72), clip=rect, alpha=False)
    image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
    width, height = image.size
    rotation = 0
    warnings = []
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT, timeout=settings.timeout)
        rotation = int(osd.get('rotate', 0))
    except pytesseract.TesseractError:
        warnings.append('Orientation could not be established automatically; inspect page orientation.')
    if rotation:
        image = image.rotate(-rotation, expand=True)
    # Affine deskew is deliberately restricted to small angles.
    gray = np.array(ImageEnhance.Contrast(ImageOps.grayscale(image)).enhance(1.3))
    gray = cv2.medianBlur(gray, 3)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    edges = cv2.HoughLinesP(255 - binary, 1, np.pi / 180, 120, minLineLength=120, maxLineGap=10)
    angles = [] if edges is None else [np.degrees(np.arctan2(y2-y1, x2-x1)) for x1,y1,x2,y2 in edges.reshape(-1,4) if abs(y2-y1) < abs(x2-x1) * .12]
    angle = float(np.median(angles)) if angles else 0.0
    matrix = cv2.getRotationMatrix2D((binary.shape[1]/2, binary.shape[0]/2), angle, 1)
    inverse = cv2.invertAffineTransform(matrix)
    binary = cv2.warpAffine(binary, matrix, (binary.shape[1], binary.shape[0]), borderValue=255)

    def box_pdf(box):
        points = []
        for x, y in [(box[0],box[1]),(box[2],box[1]),(box[2],box[3]),(box[0],box[3])]:
            x, y = inverse @ np.array([x,y,1])
            if rotation == 90:
                x, y = y, height-x
            elif rotation == 180:
                x, y = width-x, height-y
            elif rotation == 270:
                x, y = width-y, x
            points.append((rect.x0 + x * rect.width/width, rect.y0 + y * rect.height/height))
        return [float(min(p[0] for p in points)), float(min(p[1] for p in points)),
                float(max(p[0] for p in points)), float(max(p[1] for p in points))]

    data = pytesseract.image_to_data(binary, lang=settings.ocr_language, config='--psm 3',
                                    output_type=pytesseract.Output.DICT, timeout=settings.timeout)
    words, lines = [], defaultdict(list)
    for i, value in enumerate(data['text']):
        if not value.strip():
            continue
        x,y,w,h = (int(data[k][i]) for k in ('left','top','width','height'))
        word = {'text': value, 'box': (x,y,x+w,y+h), 'confidence': float(data['conf'][i])}
        words.append(word)
        lines[(data['block_num'][i], data['par_num'][i], data['line_num'][i])].append(word)
    if not words:
        raise ValueError(f'Page {page.number+1}: OCR produced no text. Manual review required.')
    confidence = sum(w['confidence'] for w in words)/len(words)
    uncertain=[f"{w['text']} ({w['confidence']:.0f})" for w in words if w['confidence']<settings.ocr_confidence]
    if uncertain:
        warnings.append('Low-confidence OCR words retained for review: '+', '.join(uncertain))
    if confidence < settings.ocr_confidence:
        warnings.append(f'Low OCR confidence {confidence:.1f}; verify words, numerical values and SKUs.')
    # Ruled table cells, excluding outer table contours. Never invent an unruled grid.
    ink = 255-binary
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(max(30,ink.shape[1]//30),1)))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(30,ink.shape[0]//30))))
    grid = cv2.add(horizontal,vertical)
    contours, hierarchy = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            x,y,w,h = cv2.boundingRect(contour)
            if hierarchy[0][index][3] >= 0 and w>40 and h>15:
                cells.append((x,y,x+w,y+h))
    consumed, records = set(), []
    # Cluster cells into separate tables using connected outer grid components.
    components, labels, stats, _ = cv2.connectedComponentsWithStats(grid)
    for component in range(1, components):
        x,y,w,h,area = stats[component]
        inside = [c for c in cells if x<=c[0] and y<=c[1] and c[2]<=x+w and c[3]<=y+h]
        if len(inside)<4:
            continue
        row_groups = []
        for cell in sorted(inside,key=lambda c:(c[1],c[0])):
            if not row_groups or abs(row_groups[-1][0][1]-cell[1])>8:
                row_groups.append([])
            row_groups[-1].append(cell)
        counts = {len(row) for row in row_groups}
        if len(counts)!=1 or min(counts)<2:
            continue
        rows = []
        for group in row_groups:
            row = []
            for cell in sorted(group):
                found = [(i,item) for i,item in enumerate(words) if cell[0] <= (item['box'][0]+item['box'][2])/2 <=cell[2] and cell[1] <= (item['box'][1]+item['box'][3])/2<=cell[3]]
                consumed.update(i for i,_ in found)
                row.append(' '.join(item['text'] for _,item in sorted(found,key=lambda p:(p[1]['box'][1]//10,p[1]['box'][0]))))
            rows.append(row)
        records.append({'text':markdown_table(rows[0],rows[1:]),'bbox':box_pdf((x,y,x+w,y+h)),
                        'kind':'table','columns':rows[0],'rows':rows[1:],'confidence':confidence})
    # Borderless/row-shaded tables: infer columns from header gaps and align
    # subsequent words to those columns. Keep an explicit manual-review flag.
    visual_lines=[]
    for i,word in sorted(enumerate(words),key=lambda pair:(pair[1]['box'][1],pair[1]['box'][0])):
        if i in consumed:
            continue
        center=(word['box'][1]+word['box'][3])/2
        line=next((line for line in reversed(visual_lines[-3:]) if abs(line[0]-center)<max(8,(word['box'][3]-word['box'][1])*.55)),None)
        if line is None:
            visual_lines.append([center,[(i,word)]])
        else:
            line[1].append((i,word))
    visual_lines.sort(key=lambda line:line[0])
    inferred_ranges=[]
    for line_index,(_,items) in enumerate(visual_lines):
        items=sorted(items,key=lambda pair:pair[1]['box'][0])
        if any(i in consumed for i,_ in items):
            continue
        header_box=box_pdf((min(w['box'][0] for _,w in items),min(w['box'][1] for _,w in items),
                            max(w['box'][2] for _,w in items),max(w['box'][3] for _,w in items)))
        if header_box[1]<rect.y0+rect.height*.1:
            continue
        groups=[[]]
        for item in items:
            if groups[-1] and item[1]['box'][0]-groups[-1][-1][1]['box'][2]>binary.shape[1]*.025:
                groups.append([])
            groups[-1].append(item)
        if not 2<=len(groups)<=6:
            continue
        starts=[group[0][1]['box'][0] for group in groups]
        if starts[-1]-starts[0]<binary.shape[1]*.3:
            continue
        columns=[' '.join(word['text'] for _,word in group) for group in groups]
        following=[]
        for _,next_items in visual_lines[line_index+1:]:
            phrase=' '.join(w['text'] for _,w in sorted(next_items,key=lambda p:p[1]['box'][0]))
            if re.match(r'^[A-Z]{2,8}-\d{2,4}[A-Z]?(?:\s|$)',phrase):
                break
            following.append(sorted(next_items,key=lambda p:p[1]['box'][0]))
        rows=[]
        table_items=list(items)
        for next_items in following:
            cells=['']*len(starts)
            for i,word in next_items:
                column=max((j for j,start in enumerate(starts) if word['box'][0]>=start-binary.shape[1]*.012),default=0)
                cells[column]+=(' ' if cells[column] else '')+word['text']
            if cells[0] and (any(cells[1:]) or not rows):
                rows.append(cells)
            elif rows:
                rows[-1]=[' '.join(v for v in (old,new) if v) for old,new in zip(rows[-1],cells)]
            table_items.extend(next_items)
        if len(rows)<2 or not any(sum(bool(v) for v in row)>=2 for row in rows):
            continue
        consumed.update(i for i,_ in table_items)
        boxes=[word['box'] for _,word in table_items]
        bbox=(min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes))
        records.append({'text':markdown_table(columns,rows),'bbox':box_pdf(bbox),'kind':'table',
                        'columns':columns,'rows':rows,'confidence':confidence})
        warnings.append('Scanned table row/column alignment was inferred; verify against the original page.')
    for group in lines.values():
        remaining = [word for word in group if not any(word is words[i] for i in consumed)]
        if not remaining:
            continue
        box = [min(w['box'][0] for w in remaining),min(w['box'][1] for w in remaining),
               max(w['box'][2] for w in remaining),max(w['box'][3] for w in remaining)]
        records.append({'text':clean(' '.join(w['text'] for w in remaining)), 'bbox':box_pdf(box),
                        'kind':'paragraph','confidence':sum(w['confidence'] for w in remaining)/len(remaining)})
    records.sort(key=lambda r:(round(r['bbox'][1]/4),r['bbox'][0]))
    warnings.append('OCR page requires visual verification of layout, table relationships and numerical values.')
    if not any(r['kind']=='table' for r in records):
        warnings.append('Unruled tables, diagrams and charts cannot be certified automatically; review readable labels and layout.')
    return records, confidence, warnings
