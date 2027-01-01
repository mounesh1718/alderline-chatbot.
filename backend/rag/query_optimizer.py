"""Conservative extractive query cleanup; never invent or trim unique text."""
import re


def remove_repeated_sentences(query):
    parts=re.split(r'(?<=[.!?])\s+',query.strip())
    seen=set()
    kept=[]
    for part in parts:
        key=re.sub(r'\s+',' ',part).strip().casefold()
        if key not in seen:
            seen.add(key)
            kept.append(part)
    return ' '.join(kept)
