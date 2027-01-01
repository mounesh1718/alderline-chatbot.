"""Deterministic checks are explicit about their semantic limits."""
import re
from decimal import Decimal,InvalidOperation
from rag.schemas import Evidence,ValidationReport
from rag.routing import SKU


def normalize(text):
    return re.sub(r'\s+',' ',text).strip()


def source_normalize(text):
    # PDF tables use Markdown delimiters and HTML line breaks. Their removal
    # changes presentation only: all words, punctuation and numbers remain.
    text=re.sub(r'<br\s*/?>',' ',text,flags=re.I)
    text=re.sub(r'([.!?])(?=[A-Za-z])',r'\1 ',text)
    return normalize(text.replace('|',' '))


def coverage_normalize(text):
    return re.sub(r'^(?:Yes|No)[,.:]\s+','',normalize(text),flags=re.I)


def only_absence_evidence(draft):
    """An explicitly missing policy detail cannot become a business prohibition."""
    absence=re.compile(r'\b(?:provides?|contains?|lists?|specifies?)\s+no\b|\bno source specifies\b|\bnot (?:documented|specified|confirmed)\b',re.I)
    return bool(draft.claims) and all(any(absence.search(q.quote) for q in claim.evidence_quotes) for claim in draft.claims)


def quantities(text):
    matches=re.findall(r'\b(\d+(?:\.\d+)?)\s*[-–]?\s*(calendar[-\s]+days?|business[-\s]+days?|hours?|months?|years?|days?|percent)\b',text,re.I)
    return [(value,re.sub(r's$','',re.sub(r'[-\s]+',' ',unit.lower()))) for value,unit in matches]


def number_values(text):
    text=re.sub(r'(?m)^\s*\d+[.)]\s+','',text)  # list labels are presentation, not policy quantities
    result=set()
    for value in re.findall(r'\b\d+(?:[.,]\d+)*\b',text):
        try:
            result.add(Decimal(value.replace(',','')))
        except InvalidOperation:
            result.add(value)
    return result


def select_evidence(plan,ranked,settings,degraded=False):
    selected=[]
    facets=[]
    query=plan.original_query.lower()
    if re.search(r'report|\d+\s*hours|expedit',query):
        facets.append(['hours','report','expedited'])
    if re.search(r'pickup|pick.up|collect|who pays',query):
        facets.append(['collection','pickup','approved'])
    if re.search(r'compatib|replacement|fit',query):
        facets.append(['compatible','fits','revision','replacement'])
    if re.search(r'warrant',query):
        facets.append(['warranty','months','defect'])
    if re.search(r'privacy|photo|retain|data',query):
        facets.append(['retention','photos','privacy'])
    usable=[p for p in ranked if settings.rerank_min_score is None or (p.relevance_score is not None and p.relevance_score>=settings.rerank_min_score)]
    # Explicit SKU filters protect product claims without removing general policy.
    skus={match.upper() for match in SKU.findall(plan.search_query)}
    if skus:
        usable=[p for p in usable if p.document_id.endswith('handbook') or
                any(sku in p.text.upper() for sku in skus) or
                p.catalog_product_sku in skus or p.product_sku in skus]
    # A combined compatibility and damage question needs evidence from each
    # document when both appear in the candidates. Never fabricate missing
    # evidence or force document diversity on single-topic questions.
    if re.search(r'compatib|\bfit\b|fits|replacement',query) and re.search(r'damag|broken|crack|pickup|collection',query):
        product=next((p for p in usable if p.document_id.endswith('catalog-and-care-guide') and
                      re.search(r'compatib|\bfit|shade|adapter',p.text,re.I)),None)
        policy=next((p for p in usable if p.document_id.endswith('handbook') and
                     re.search(r'damag|pickup|collection|report',p.text,re.I)),None)
        selected.extend(p for p in (product,policy) if p is not None)
    # Worked examples can outrank their governing policy. Retain the referenced
    # base rules already present in the candidate pool instead of increasing K.
    if usable and re.search(r'example|scenario|worked',usable[0].heading or '',re.I):
        references=set(re.findall(r'\b[A-Z]{3}-\d{2}\b',usable[0].text))
        underlying=[p for p in usable if (p.subheading or p.heading or '').split(' ')[0] in references]
        selected.extend(underlying[:min(2,settings.final_top_k)])
    for facet in facets:
        match=next((p for p in usable if any(word in p.text.lower() for word in facet) and p.chunk_id not in {v.chunk_id for v in selected}),None)
        if match:
            selected.append(match)
    for passage in usable:
        if passage.chunk_id not in {p.chunk_id for p in selected}:
            selected.append(passage)
        if len(selected)>=settings.final_top_k:
            break
    selected=selected[:settings.final_top_k]
    selected=[p.model_copy(update={'source_id':f'S{i+1}'}) for i,p in enumerate(selected)]
    return Evidence(evidence_status='partial' if selected else 'insufficient',selected_chunks=selected,
        checks={'metadata':'validated','authorization':'public_active_manifest','semantic_support':'unchecked_until_generation',
                'ocr_fidelity':'manual_review_pending' if any('ocr' in p.extraction_method for p in selected) else 'native',
                'reranking':'degraded_stricter_validation' if degraded else 'completed'})


def validate_draft(draft,packet):
    report=ValidationReport()
    by_id={p.source_id:p for p in packet.evidence.selected_chunks}
    if re.search(r'\[(?:S|W)\d+\]|(?:P\d{3}_B\d+)|alderline-.*_C\d+|system[_ ]instruction|\b(?:RET|DMG|RFD|PRC|ZON|WAR|DEF|ESC|PRI|CAS|ADM)-\d{2}[A-Z]?\b',draft.answer,re.I):
        report.errors.append('Internal identifiers must not appear in the answer')
    if draft.requires_human_review or draft.answer_status=='review_required':
        report.errors.append('Unapproved review draft must not be displayed')
    if draft.answer_status in ['insufficient_evidence','clarification_required','out_of_scope']:
        if draft.source_ids or draft.claims:
            report.errors.append('A fallback cannot contain verified business claims or citations')
        else:
            report.citations_valid=True
        return report
    if not draft.claims or not draft.source_ids or not set(draft.source_ids)<=by_id.keys():
        report.errors.append('Missing or unknown supporting sources')
        return report
    if coverage_normalize(draft.answer)!=coverage_normalize(' '.join(c.text for c in draft.claims)):
        # The complete answer must be independently verified before publication;
        # literal duplication is not a reliable test of semantic completeness.
        report.requires_semantic_check=True
    cited=set()
    for claim in draft.claims:
        if not set(claim.source_ids)<=by_id.keys():
            report.errors.append('Claim contains an unknown source')
            continue
        quoted={}
        for item in claim.evidence_quotes:
            if item.source_id not in claim.source_ids or item.source_id not in by_id or source_normalize(item.quote) not in source_normalize(by_id[item.source_id].text):
                report.errors.append('Evidence quote is not present in its cited source')
            else:
                quoted[item.source_id]=item.quote
        if set(quoted)!=set(claim.source_ids):
            report.errors.append('Each claim source requires a matching exact quote')
        source_text=' '.join(by_id[s].text for s in claim.source_ids)
        evidence_text=' '.join(quoted.values())
        cited.update(claim.source_ids)
        # A document stating that it does not specify a route is not proof
        # that the business prohibits that route.
        absence=r'\b(?:policy|documents?|passages?|sources?|information|it)\b[^.\n]{0,100}\b(?:provides?|contains?|lists?|specifies?)\s+no\b|\bnot (?:documented|specified|confirmed)\b'
        prohibition=r"\b(?:does not|doesn't|do not|don't|cannot|can't|will not|won't|is not offered|are not offered)\b|\b(?:offers?|provides?|supports?|has|accepts?)\s+no\b|\bno\b[^.!?]{0,55}\b(?:offered|available|supported|accepted|exists)\b"
        if re.search(absence,source_text,re.I) and re.search(prohibition,claim.text,re.I):
            report.errors.append('Absence of a policy detail does not establish a prohibition')
        # User-provided quantities may be referenced, but cannot become policy units.
        allowed_numbers=number_values(source_text+' '+packet.user_question)
        if not number_values(claim.text)<=allowed_numbers:
            report.errors.append('Answer introduces an unsupported number')
        for value,unit in quantities(claim.text):
            user_report=(unit=='hour' and re.search(r'report',claim.text,re.I)
                and re.search(r'(?:after|at)\s+'+re.escape(value)+r'\s+hours?',claim.text,re.I)
                and re.search(r'(?:after|at)\s+'+re.escape(value)+r'\s+hours?',packet.user_question,re.I))
            if not user_report and (value,unit) not in quantities(source_text):
                report.errors.append('A policy quantity or time unit changed')
        if re.search(r'\b(?:Alderline|we)\b.{0,35}(?:covers?|pays?|free)',claim.text,re.I) and re.search(r'if.{0,35}approved',source_text,re.I) and not re.search(r'if|approved|approval|subject to',claim.text,re.I):
            report.errors.append('Required approval condition is missing')
        if re.search(r'reimburse|shipping\s+(?:cap|cost)|cap.{0,30}(?:INR|₹)',claim.text,re.I):
            if re.search(r'documented',source_text,re.I) and not re.search(r'document|receipt|proof',claim.text,re.I):
                report.errors.append('Required documentation condition is missing')
            if re.search(r'if pickup is unavailable',source_text,re.I) and not re.search(r'pickup.{0,25}(?:unavailable|not available)|(?:unavailable|not available).{0,25}pickup',claim.text,re.I):
                report.errors.append('Pickup availability condition is missing')
        claimed_skus=set(re.findall(r'\b(?:FUR|LMP|SHA|PWR|TBL|STO)-[A-Z0-9-]+\b',claim.text))
        if any(sku not in source_text for sku in claimed_skus):
            report.errors.append('Unsupported product identifier')
    if cited!=set(draft.source_ids):
        report.errors.append('Global and claim-level citations differ')
    allowed=number_values(' '.join(by_id[s].text for s in cited)+' '+packet.user_question)
    if not number_values(draft.answer)<=allowed:
        report.errors.append('Full answer introduces an unsupported number')
    if re.search(r'report|qualif|expedit',packet.user_question,re.I) and re.search(r'\d+\s*hours',packet.user_question,re.I):
        deadlines={value for p in packet.evidence.selected_chunks for value in re.findall(r'within\s+(\d+)\s+hours',p.text,re.I)}
        if len(deadlines)==1:
            value=next(iter(deadlines))
            if not re.search(r'\b'+re.escape(value)+r'(?:\s+(?:elapsed\s+)?hours\b|\s*[-–]\s*hour\b)',draft.answer,re.I):
                report.errors.append(f'Include the governing reporting window of {value} hours')
    report.citations_valid=not any('source' in e.lower() or 'quote' in e.lower() or 'citation' in e.lower() for e in report.errors)
    report.grounding_status='quote_checked' if not report.errors else 'unsupported'
    return report
