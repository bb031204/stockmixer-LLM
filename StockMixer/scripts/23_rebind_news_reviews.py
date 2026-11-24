"""Rebind existing restrictions only when text, source body and all reviewed claims are unchanged."""
import argparse,copy,json,sys
from pathlib import Path
P=Path(__file__).resolve().parents[1]
if not (P/'news_fusion').exists():P=Path(r'D:\finance\model\StockMixer+llm\StockMixer')
sys.path.insert(0,str(P))
from news_fusion.io import digest,digest_file,file_manifest,read_records,write_json,write_records,new_artifact,now
from news_fusion.sample_review import claim_pin,apply_review
from news_fusion.source_adapter import Snapshot,adapt_one
from news_fusion.inputs import normalize_article


FIELDS=('input_text_hash','impact_scope','industry_impacts','market_scope','scope_evidence')


def rebind_row(review,before,after):
    if review['claim_pin']!=claim_pin(before):raise ValueError('Original review is not bound to the supplied old article')
    if before['source_id']!=after['source_id'] or any(before.get(key)!=after.get(key) for key in FIELDS):
        raise ValueError('Reviewed text or claims changed; re-review is required')
    if before.get('upstream_analysis',{}).get('content_hash')!=after.get('upstream_analysis',{}).get('content_hash'):
        raise ValueError('Reviewed source body changed; re-review is required')
    result=copy.deepcopy(review);result['claim_pin']=claim_pin(after)
    result['metadata_rebinding']={'previous_claim_pin':review['claim_pin'],'rebound_at':now(),
        'previous_record_hash':before['source_record_hash'],'new_record_hash':after['source_record_hash'],
        'text_and_all_reviewed_claims_unchanged':True,'new_human_approval':False}
    return result


def run(review_dir,old_articles,source_bundle,output):
    review_dir=Path(review_dir);old_articles=Path(old_articles);source_bundle=Path(source_bundle)
    m=json.loads((review_dir/'manifest.json').read_text(encoding='utf-8'))
    if m.get('kind')!='source_bound_semantic_sample_v1' or digest_file(review_dir/'reviews.jsonl')!=m['files']['reviews.jsonl']:
        raise ValueError('Original review artifact is invalid')
    old_root=old_articles.parent;old_manifest=json.loads((old_root/'manifest.json').read_text(encoding='utf-8'))
    relative=old_articles.relative_to(old_root).as_posix()
    if old_manifest['files'].get(relative)!=digest_file(old_articles):raise ValueError('Old article snapshot changed')
    source_manifest=json.loads((source_bundle/'manifest.json').read_text(encoding='utf-8'))
    if json.loads((source_bundle/'acceptance.json').read_text(encoding='utf-8')).get('passed') is not True:
        raise ValueError('New source bundle is not accepted')
    old={a['source_id']:normalize_article(a) for a in read_records(old_articles)}
    reader=Snapshot(source_bundle/'adapted',('US',));new=[];reviews=[]
    for review in read_records(review_dir/'reviews.jsonl'):
        sid=review['source_id'];relative='data/US/'+sid+'.json'
        row=reader.json(relative);record,_,_=adapt_one(reader,row,{'US'})
        if record['adapter_status']!='ready':raise ValueError('Reviewed new record is not ready: '+sid)
        article=normalize_article(record);new.append(article)
        reviews.append(rebind_row(review,old[sid],article))
    for relative,pin in reader.hashes.items():
        if source_manifest['files'].get('adapted/'+relative)!=pin:raise ValueError('New review source is not pinned')
    reader.verify()
    with new_artifact(output) as directory:
        write_records(directory/'reviews.jsonl',reviews)
        write_json(directory/'manifest.json',{'kind':'source_bound_semantic_sample_v1','created_at':now(),
            'sample_count':len(reviews),'human_confirmed_samples':0,'method':'Metadata-only rebinding of unchanged reviewed claims; no new semantic approval',
            'parent_review_manifest_sha256':digest_file(review_dir/'manifest.json'),
            'source_bundle_manifest_sha256':digest_file(source_bundle/'manifest.json'),
            'old_articles_sha256':digest_file(old_articles),'source_sample_inputs_sha256':digest(reader.hashes),
            'files':file_manifest(directory)})
    _,summary=apply_review(new,output)
    return {'output':str(output),'review_replay':summary,'new_human_approval':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('review-dir','old-articles','source-bundle','output'):parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args();print(json.dumps(run(args.review_dir,args.old_articles,args.source_bundle,args.output),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
