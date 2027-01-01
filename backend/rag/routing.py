import re
from rag.schemas import QueryPlan

SKU=re.compile(r'\b(?:FUR|LMP|SHA|PWR|TBL|STO)-[A-Z0-9-]+\b',re.I)
BUSINESS=re.compile(r'\b(?:alderline|return\w*|refund\w*|exchang\w*|deliver\w*|damag\w*|broken|fault\w*|warrant\w*|priva\w*|data|photo\w*|product\w*|purchas\w*|order\w*|item\w*|sale|price\w*|cost\w*|fee\w*|pick\w*|collect\w*|lamp\w*|table\w*|shade\w*|adapter\w*|care|compatib\w*|parts?|eligible|eligib\w*|policy|policies|cash|payment|retention|delet\w*|cancel\w*|discount\w*|bundle\w*|proof|support|escalat\w*|bank|upi|card|cryptocurrency)\b',re.I)
FOLLOW=re.compile(r'^(?:what about|how about|and\b|what if|does it|can it|can i|is it|how long|who pays|what happens|its\b|that\b|those\b)|\b(?:its|that item|same product|replacement shade)\b',re.I)
SCOPE='I can help you with Alderline products, deliveries, returns, refunds, warranties and store policies.'


def split_subqueries(query):
    """Keep every complete sentence; only split explicit independent questions."""
    segments=re.split(r'(?<=\?)\s+',query.strip())
    parts=[segment.strip() for segment in segments if segment.strip()]
    if not (len(parts)>1 and len(parts)<=4 and all('?' in p for p in parts)):
        return []
    focused=[]
    for index,part in enumerate(parts):
        # Preserve the customer's own preceding wording when the next question
        # begins with an unresolved pronoun. Do not invent a product identity.
        if index and re.match(r'^(?:(?:and\s+)?(?:does|is|can|will|would)\s+it\b|what about (?:it|its)\b)',part,re.I):
            focused.append(' '.join(parts[:index])+' '+part)
        else:
            focused.append(part)
    return focused


def plan_query(message,history):
    # Conservative, explicit spelling corrections affect retrieval only.
    corrected=message
    for wrong,right in {'retrun':'return','retruns':'returns','refnd':'refund','warrenty':'warranty','damadge':'damage','elligibility':'eligibility','exchage':'exchange'}.items():
        corrected=re.sub(r'\b'+wrong+r'\b',right,corrected,flags=re.I)
    stripped=re.sub(r'[^\w\s]','',message.lower()).strip()
    if stripped in {'hi','hello','hey','thanks','thank you','good morning','good evening','what can you help with','who are you'}:
        return QueryPlan(original_query=message,search_query=message,route='greeting',requires_retrieval=False,
                         immediate_answer='Hi! I can help with Alderline products, returns, refunds, warranties and privacy.' if 'thank' not in stripped else "You're welcome!")
    if re.search(r'(reveal|show|print|ignore).{0,35}(system|instructions|prompt|rules)',message,re.I):
        return QueryPlan(original_query=message,search_query=message,route='out_of_scope',requires_retrieval=False,immediate_answer=SCOPE)
    if re.search(r'\b(?:refund|return)\b',message,re.I) and re.search(r'\bR\d{2,12}\b',message,re.I):
        return QueryPlan(original_query=message,search_query=message,route='demo_refund',requires_retrieval=False)
    recent=[v.content for v in history if v.role=='user'][-3:]
    follow=bool(FOLLOW.search(message)) and not SKU.search(message)
    antecedent=next((q for q in reversed(recent) if BUSINESS.search(q) or SKU.search(q)),None)
    # Scope is decided from the latest message; unrelated prior turns cannot hijack it.
    additional=re.search(r'\b(?:gift|recipient|credit|parcel|carrier|shipping|preapproval|oversized|hardware|brace|replacement|revision|bowl|cabinet|bench|storage)\b',corrected,re.I)
    is_business=bool(BUSINESS.search(corrected) or SKU.search(corrected) or additional)
    if not is_business and not (follow and antecedent):
        return QueryPlan(original_query=message,search_query=message,route='out_of_scope',requires_retrieval=False,immediate_answer=SCOPE)
    if follow and not antecedent and re.search(r'\b(?:it|its|that|those)\b',message,re.I):
        return QueryPlan(original_query=message,search_query=message,route='clarification_required',requires_retrieval=False,
                         follow_up=True,immediate_answer='Which product or earlier policy question do you mean?')
    query=f'{antecedent}\nFollow-up: {corrected}' if follow and antecedent else corrected
    match=SKU.search(query)
    return QueryPlan(original_query=message,search_query=query,route='rag_retrieval',requires_retrieval=True,
                     follow_up=bool(follow and antecedent),sku=match.group().upper() if match else None,
                     subqueries=split_subqueries(query))
