"""Conservative cleaning; removed layout blocks remain in extraction artifacts."""
import re
from collections import Counter


def clean(text):
    # Do not guess whether a hyphen is lexical: preserve ambiguous hyphenation.
    lines = [re.sub(r'[\t \u00a0]+', ' ', line).strip() for line in text.splitlines()]
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()


def mark_repeated_layout(pages, sizes):
    candidates = []
    for page, (_, height) in zip(pages, sizes):
        entries = []
        for block in page.blocks:
            y0, y1 = block.bounding_box[1], block.bounding_box[3]
            # Narrow margin zones only. Never remove ordinary body repetitions.
            if y1 < height * .075 or y0 > height * .94:
                key = re.sub(r'\b\d+\b', '#', block.text) if y0 > height * .94 else block.text
                entries.append((key, block))
        candidates.append(entries)
    counts = Counter(key for entries in candidates for key in set(k for k, _ in entries))
    threshold = max(2, int(len(pages) * .6 + .999))
    for entries in candidates:
        for key, block in entries:
            if counts[key] >= threshold:
                block.excluded_as_layout = True


def markdown_table(columns, rows):
    def row(values):
        return '| ' + ' | '.join(v.replace('|', '\\|').replace('\n', '<br>') for v in values) + ' |'
    return '\n'.join([row(columns), row(['---'] * len(columns)), *(row(r) for r in rows)])
