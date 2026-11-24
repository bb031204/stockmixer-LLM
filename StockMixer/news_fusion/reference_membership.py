"""Explicit undated dataset references for exploratory retrospective experiments only."""
from pathlib import Path
from .industry_mapping import reference_inputs


def memberships(axis, dictionary, archive, sp500, known_from):
    references, _, pins = reference_inputs(archive, sp500, dictionary)
    from .reference_supplement import load_supplement
    supplement={row['stock_uid']:row for row in load_supplement(dictionary)}
    result = []
    for i, uid in enumerate(axis.stock_uids):
        ticker = axis.source.get('tickers', [s.split(':', 1)[1] for s in axis.stock_uids])[i]
        keys = sorted(set(references[axis.dataset].get(ticker, [])))
        if len(keys) > 1:
            raise ValueError('Conflicting reference industry: ' + uid)
        for key in keys:
            entry = dictionary.by_key[key]
            result.append(dict(dataset=axis.dataset, stock_uid=uid, array_index=i, dataset_ticker=ticker,
                industry_key=key, industry_standard=entry['industry_standard'], industry_version=entry['industry_version'],
                industry_code=entry['industry_code'], industry_name=entry['name'], exposure_weight=1.0,
                verification_status='reference_only', membership_basis='undated_dataset_reference',
                mapping_source=entry['source'], evidence=entry['name'], known_from=known_from,
                valid_from=None, valid_to=None, historical_validity_verified=False,
                reference_source_sha256=entry['source_sha256']))
            if uid in supplement:
                proof=supplement[uid]
                if proof['array_index']!=i or proof['dataset_ticker']!=ticker or proof['industry_key']!=key:
                    raise ValueError('Supplement does not match the frozen stock axis')
                result[-1].update(mapping_source=proof['source_url'],
                    evidence=proof['source_symbol']+' / '+proof['reference_security_name']+' / '+entry['name'],
                    reference_source_sha256=proof['source_sha256'],reference_match_method=proof['match_method'],
                    reference_date=proof.get('reference_date'),reference_supplement_version='20261119_v1')
                result[-1]['known_from']=proof['known_from']
    from .cross_classification import load_cross
    existing={(r['stock_uid'],r['industry_standard'],r['industry_version']):r['industry_code'] for r in result}
    for row in load_cross(dictionary):
        if row['dataset']!=axis.dataset:continue
        i=row['array_index']
        if type(i) is not int or not 0<=i<len(axis.stock_uids) or axis.stock_uids[i]!=row['stock_uid']:
            raise ValueError('Cross-classification does not match the frozen stock axis')
        ticker=axis.source.get('tickers',[s.split(':',1)[1] for s in axis.stock_uids])[i]
        if ticker!=row['dataset_ticker']:raise ValueError('Cross-classification ticker differs from stock axis')
        identity=(row['stock_uid'],row['industry_standard'],row['industry_version'])
        if identity in existing:
            if existing[identity]!=row['industry_code']:raise ValueError('Cross-reference conflicts with primary reference')
            continue
        existing[identity]=row['industry_code'];result.append(dict(row,
            exposure_weight=1.0,membership_basis='undated_dataset_reference',
            mapping_source=row['source_url'],evidence=row['source_security_name']+' / '+row['industry_name']))
    from .additional_reference import load_additional
    for row in load_additional(dictionary):
        if row['dataset']!=axis.dataset:continue
        i=row['array_index']
        if not 0<=i<len(axis.stock_uids) or axis.stock_uids[i]!=row['stock_uid']:
            raise ValueError('Additional reference does not match frozen stock axis')
        ticker=axis.source.get('tickers',[s.split(':',1)[1] for s in axis.stock_uids])[i]
        if ticker!=row['dataset_ticker']:raise ValueError('Additional reference ticker differs from stock axis')
        identity=(row['stock_uid'],row['industry_standard'],row['industry_version'])
        if identity in existing and existing[identity]!=row['industry_code']:
            raise ValueError('Additional reference conflicts with existing classification')
        # Prefer the actual issuer assignment evidence over the generic taxonomy source.
        result=[r for r in result if (r['stock_uid'],r['industry_standard'],r['industry_version'])!=identity]
        result.append(dict(row,exposure_weight=1.0,membership_basis='undated_dataset_reference',
                           mapping_source=row['source_url'],evidence=row['source_security_name']+' / '+row['industry_name']))
        existing[identity]=row['industry_code']
    return result


def add_references(verified, references):
    # Different classifications remain distinct; no guessed SIC-to-TRSR/GICS crosswalk.
    historical = {(m['stock_uid'], m['industry_standard'], m['industry_version']) for m in verified}
    return verified + [r for r in references if (r['stock_uid'], r['industry_standard'], r['industry_version']) not in historical]
