"""Replay Qwen semantic judgments from the exact pinned article audit, not keywords."""
import hashlib,json,math,re
from .io import digest
from .source_proof import bound_quote

POLICY='semantic_evidence_v2'

def semantic_claim(article,item,scope,minimum=.75,field='industry_impacts'):
    if item.get('grounding_policy')!=POLICY:return False
    proof=article.get('upstream_analysis') or {};bundle=proof.get('bound_source_evidence') or {}
    try:
        raw=bundle['audit_json'];audit=json.loads(raw)
        if hashlib.sha256(raw.encode('utf-8')).hexdigest()!=proof['audit']['sha256']:return False
        if (proof['audit']['record_hash_matches'] is not True or proof['record_hash']!=article['source_record_hash']
                or audit['record_hash']!=article['source_record_hash'] or audit['source_id']!=article['source_id']
                or scope not in audit.get('impact_scope',[]) or scope not in article.get('impact_scope',[])):return False
        row=item['scope_judgment'];q=row['quote'];r=row['rationale'];score=row['confidence']
        if row['scope']!=scope or not isinstance(q,str) or not 8<=len(q)<=180 or not isinstance(r,str) or not 8<=len(r)<=300:return False
        if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not minimum<=score<=1:return False
        canonical=lambda x:{k:x.get(k) for k in ('scope','quote','rationale','confidence')}
        if not any(canonical(x)==canonical(row) for x in audit.get('impact_scope_evidence',[])):return False
        source=(article.get('title') or '')+' '+(article.get('summary') or '')
        if q not in source and not bound_quote(article,'impact_scope_evidence',q):return False
        if field=='industry_impacts':
            from .upstream import industry_impact
            if not any(digest(industry_impact(x))==digest(industry_impact(item)) for x in audit.get(field,[])):return False
            meta=audit.get('industry_dictionary') or {}
            if meta.get('grounding_policy')!=POLICY or item.get('industry_key') not in meta.get('candidate_keys',[]):return False
        elif not any(digest(x)==digest(item) for x in audit.get(field,[])):return False
        return True
    except (KeyError,TypeError,ValueError,AttributeError):return False

def industry_selection(dictionary,article,item,key,quote,name,minimum=.75):
    if item.get('grounding_policy')==POLICY:
        return semantic_claim(article,item,'industry',minimum)
    lexical=dictionary.selection_valid(key,name) and dictionary.evidence_matches(key,quote)
    return lexical
