"""Build and verify dated SEC-SIC industry memberships from EDGAR 8-K index observations.

Keeps the existing single-day master_data.py validator and artifacts untouched while
supporting explicit, auditable validity policies for 8-K index-page SIC observations:
  - bracketed_interpolation (retrospective-only): contiguous same-CIK, same-SIC
    observations within max_gap_days (default 400); no extrapolation before the first
    or after the last observation, and no interpolation across SIC changes.
  - pit_locf (PIT-eligible): carry each observation forward until the next observation
    or max_gap_days (default 120), with known_from bound to SEC accepted_at.
  - point_only (PIT-eligible ablation): valid on the single observation date only.
"""
import json
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from .io import (
    digest,
    digest_file,
    file_manifest,
    new_artifact,
    now,
    read_records,
    verify_files,
    write_json,
    write_records,
)
from .relations import axis_identity, overlaps
from .time_axis import timestamp
from .validation import integer

ARTIFACT_KIND = 'sec_8k_index_sic_memberships'
SCHEMA_VERSION = 'edgar_8k_sic_membership_v1'
POLICIES = ('bracketed_interpolation', 'pit_locf', 'point_only')
DEFAULT_MAX_GAP_DAYS = {
    'bracketed_interpolation': 400,
    'pit_locf': 120,
    'point_only': None,
}
VALIDITY_BASIS = {
    'bracketed_interpolation': 'sec_8k_index_sic_bracketed_interpolation',
    'pit_locf': 'sec_8k_index_sic_pit_locf',
    'point_only': 'sec_8k_index_sic_dated_observation_only',
}
RETROSPECTIVE_ONLY_BASES = frozenset({'sec_8k_index_sic_bracketed_interpolation'})


def validate_settings(settings):
    from .configuration import mapping, nonempty
    mapping(settings, ('artifact', 'source_filings', 'policy', 'max_gap_days'), 'edgar_8k_sic')
    nonempty(settings['artifact'], 'edgar_8k_sic.artifact', True)
    nonempty(settings['source_filings'], 'edgar_8k_sic.source_filings', True)
    policy = settings['policy']
    if policy not in POLICIES:
        raise ValueError('edgar_8k_sic.policy must be one of: ' + ', '.join(POLICIES))
    gap = settings['max_gap_days']
    if policy == 'point_only':
        if gap is not None:
            integer(gap, 'edgar_8k_sic.max_gap_days', 1, 3650)
    else:
        integer(gap, 'edgar_8k_sic.max_gap_days', 1, 3650)


def resolve_filings_file(path):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / 'filings_8k.jsonl'
    if not path.is_file():
        raise FileNotFoundError('8-K filings file not found: ' + str(path))
    return path


def _normalized_cik(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{1,10}', value.strip()):
        raise ValueError('Invalid 8-K CIK: ' + str(value))
    return '%010d' % int(value.strip())


def _ny_observation_date(accepted_at):
    if not isinstance(accepted_at, str) or not accepted_at.strip():
        raise ValueError('8-K observation lacks accepted_at timestamp')
    stamp = timestamp(accepted_at)
    if stamp > timestamp(now()):
        raise ValueError('8-K observation has future accepted_at timestamp: ' + accepted_at)
    return stamp, stamp.tz_convert('America/New_York').strftime('%Y-%m-%d')


def parse_observations(filings_path, axis, dictionary):
    """Extract compact, axis-verified, dated SEC-SIC observations from filings_8k.jsonl."""
    filings_file = resolve_filings_file(filings_path)
    stock_index = {uid: i for i, uid in enumerate(axis.stock_uids)}
    tickers = axis.source.get('tickers', [u.split(':', 1)[1] for u in axis.stock_uids])
    by_key = {}
    skipped = Counter()
    raw_filings = 0
    matched_filings = 0

    with filings_file.open('r', encoding='utf-8') as stream:
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    'Malformed JSON in %s at line %d (collection may still be writing): %s'
                    % (filings_file, line_no, error)
                ) from error
            if not isinstance(record, dict) or record.get('schema') != 'edgar_8k_v1':
                raise ValueError('Unsupported 8-K record schema at line %d' % line_no)
            raw_filings += 1
            if record.get('acceptance_consistent') is not True:
                skipped['inconsistent_acceptance'] += 1
                continue
            raw_sic = record.get('index_sic')
            if raw_sic is None or not str(raw_sic).strip():
                skipped['missing_index_sic'] += 1
                continue
            sic = str(raw_sic).strip()
            if not re.fullmatch(r'\d{4}', sic):
                raise ValueError('Invalid 4-digit 8-K index_sic at line %d: %r' % (line_no, raw_sic))
            if ('SEC-SIC', 'EDGAR-SIC', sic) not in dictionary.by_code:
                raise ValueError('8-K SEC-SIC code absent from pinned dictionary: ' + sic)
            cik = _normalized_cik(record.get('cik'))
            stamp, obs_date = _ny_observation_date(record.get('accepted_at'))
            accession = record.get('accession')
            source_id = record.get('source_id')
            index_page = record.get('index_page') or record.get('url')
            if not all(isinstance(v, str) and v.strip() for v in (accession, source_id, index_page)):
                raise ValueError('8-K record lacks accession/source_id/index_page at line %d' % line_no)
            stocks = record.get('stocks') or []
            if not isinstance(stocks, list):
                raise ValueError('8-K stocks field must be a list at line %d' % line_no)
            matched_here = False
            for stock in stocks:
                if not isinstance(stock, dict):
                    raise ValueError('8-K stock entry must be a mapping at line %d' % line_no)
                if stock.get('dataset') != axis.dataset:
                    continue
                uid = stock.get('stock_uid')
                idx = stock.get('array_index')
                ticker = stock.get('ticker')
                if uid not in stock_index or type(idx) is not int or idx != stock_index[uid] or ticker != tickers[idx]:
                    raise ValueError('8-K stock identity differs from frozen %s axis: %r' % (axis.dataset, stock))
                matched_here = True
                obs = {
                    'dataset': axis.dataset,
                    'stock_uid': uid,
                    'array_index': idx,
                    'dataset_ticker': ticker,
                    'cik': cik,
                    'accession': accession,
                    'source_id': source_id,
                    'index_page': index_page,
                    'filing_date': record.get('filing_date'),
                    'accepted_at': record['accepted_at'],
                    'observation_date': obs_date,
                    'index_sic': sic,
                    'index_sic_basis': record.get('index_sic_basis')
                    or 'filer SIC shown on this accession index page (dated observation)',
                }
                key = (uid, cik, obs_date)
                existing = by_key.get(key)
                if existing is not None:
                    if existing[1]['index_sic'] != sic:
                        raise ValueError(
                            'Conflicting 8-K index SIC on %s for %s (CIK %s): %s vs %s'
                            % (obs_date, uid, cik, existing[1]['index_sic'], sic)
                        )
                    skipped['same_day_duplicate'] += 1
                    if (stamp, accession) < (existing[0], existing[1]['accession']):
                        by_key[key] = (stamp, obs)
                else:
                    by_key[key] = (stamp, obs)
            if matched_here:
                matched_filings += 1
            else:
                skipped['other_dataset'] += 1

    observations = [obs for _, obs in by_key.values()]
    observations.sort(key=lambda o: (o['array_index'], o['cik'], o['observation_date'], o['accession']))
    stats = {
        'raw_filings': raw_filings,
        'matched_filings': matched_filings,
        'unique_observations': len(observations),
        'skipped': dict(skipped),
    }
    return observations, stats


def derive_memberships(observations, axis, dictionary, policy, max_gap_days=None):
    """Deterministically build SEC-SIC membership intervals from dated 8-K observations."""
    if policy not in POLICIES:
        raise ValueError('Unknown 8-K SEC-SIC policy: ' + str(policy))
    if policy == 'point_only':
        if max_gap_days is not None:
            integer(max_gap_days, 'max_gap_days', 1, 3650)
    else:
        if max_gap_days is None:
            max_gap_days = DEFAULT_MAX_GAP_DAYS[policy]
        integer(max_gap_days, 'max_gap_days', 1, 3650)

    grouped = defaultdict(list)
    seen_dates = set()
    for obs in observations:
        if not axis_identity(axis, obs):
            raise ValueError('Observation belongs to another dataset: ' + str(obs.get('dataset')))
        cik = _normalized_cik(obs.get('cik'))
        sic = str(obs.get('index_sic') or '').strip()
        entry = dictionary.by_code.get(('SEC-SIC', 'EDGAR-SIC', sic))
        if entry is None:
            raise ValueError('Observation SEC-SIC code absent from pinned dictionary: ' + sic)
        _, expected_date = _ny_observation_date(obs.get('accepted_at'))
        obs_date = obs.get('observation_date')
        if obs_date != expected_date:
            raise ValueError('Observation date differs from NY accepted_at date: ' + str(obs_date))
        for field in ('accession', 'index_page'):
            if not isinstance(obs.get(field), str) or not obs[field].strip():
                raise ValueError('Observation lacks ' + field)
        date_key = (obs['stock_uid'], cik, obs_date)
        if date_key in seen_dates:
            raise ValueError('Duplicate observation date for one stock/CIK: ' + str(date_key))
        seen_dates.add(date_key)
        grouped[(obs['stock_uid'], obs['array_index'], obs['dataset_ticker'], cik)].append(obs)

    rows = []
    basis = VALIDITY_BASIS[policy]

    def make_row(uid, idx, ticker, cik, sic, start_obs, end_obs, valid_from, valid_to, known_from, extra):
        entry = dictionary.by_code[('SEC-SIC', 'EDGAR-SIC', sic)]
        row = {
            'dataset': axis.dataset,
            'stock_uid': uid,
            'array_index': idx,
            'dataset_ticker': ticker,
            'cik': cik,
            'security_id': 'SEC-CIK:%s:EDGAR-8K:%s' % (cik, ticker),
            'industry_key': entry['key'],
            'industry_standard': 'SEC-SIC',
            'industry_version': 'EDGAR-SIC',
            'industry_code': sic,
            'industry_name': entry['name'],
            'exposure_weight': 1.0,
            'valid_from': valid_from,
            'valid_to': valid_to,
            'known_from': known_from,
            'mapping_source': start_obs['index_page'],
            'reviewed_by': 'sec_8k_index_sic_builder_v1',
            'review_method': 'deterministic_sec_8k_index_sic_' + policy,
            'verification_status': 'verified',
            'validity_basis': basis,
            'retrospective_only': policy == 'bracketed_interpolation',
            'dictionary_sha256': dictionary.sha256,
            'start_accession': start_obs['accession'],
            'end_accession': end_obs['accession'],
            'start_accepted_at': start_obs['accepted_at'],
            'end_accepted_at': end_obs['accepted_at'],
        }
        row.update(extra)
        return row

    for (uid, idx, ticker, cik), group in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][3])):
        group.sort(key=lambda o: (o['observation_date'], o['accession']))
        if policy == 'bracketed_interpolation':
            run_start = group[0]
            run_end = group[0]
            run_sic = group[0]['index_sic']
            run_count = 1
            run_max_gap = 0

            def emit_run():
                entry = dictionary.by_code[('SEC-SIC', 'EDGAR-SIC', run_sic)]
                end_exclusive = (date.fromisoformat(run_end['observation_date']) + timedelta(days=1)).isoformat()
                rows.append(
                    make_row(
                        uid,
                        idx,
                        ticker,
                        cik,
                        run_sic,
                        run_start,
                        run_end,
                        run_start['observation_date'],
                        end_exclusive,
                        # Closing observation is future relative to interior dates; bind known_from to it.
                        run_end['accepted_at'],
                        {
                            'interval_interpolated': run_count > 1,
                            'observation_count': run_count,
                            'max_observation_gap_days': run_max_gap,
                            'max_gap_days_policy': max_gap_days,
                            'end_mapping_source': run_end['index_page'],
                            'evidence': (
                                'SEC 8-K index SIC %s (%s) bracketed across %d dated observations '
                                'for CIK %s (%s to %s).'
                                % (run_sic, entry['name'], run_count, cik, run_start['accession'], run_end['accession'])
                            ),
                        },
                    )
                )

            for obs in group[1:]:
                gap = (date.fromisoformat(obs['observation_date']) - date.fromisoformat(run_end['observation_date'])).days
                if obs['index_sic'] == run_sic and gap <= max_gap_days:
                    run_end = obs
                    run_count += 1
                    run_max_gap = max(run_max_gap, gap)
                else:
                    emit_run()
                    run_start = obs
                    run_end = obs
                    run_sic = obs['index_sic']
                    run_count = 1
                    run_max_gap = 0
            emit_run()
        elif policy == 'pit_locf':
            for i, obs in enumerate(group):
                sic = obs['index_sic']
                entry = dictionary.by_code[('SEC-SIC', 'EDGAR-SIC', sic)]
                d0 = date.fromisoformat(obs['observation_date'])
                cap_end = d0 + timedelta(days=max_gap_days)
                if i + 1 < len(group):
                    next_day = date.fromisoformat(group[i + 1]['observation_date'])
                    end_day = min(cap_end, next_day)
                else:
                    end_day = cap_end
                rows.append(
                    make_row(
                        uid,
                        idx,
                        ticker,
                        cik,
                        sic,
                        obs,
                        obs,
                        obs['observation_date'],
                        end_day.isoformat(),
                        obs['accepted_at'],
                        {
                            'interval_interpolated': False,
                            'observation_count': 1,
                            'carry_forward_cap_days': max_gap_days,
                            'evidence': (
                                'SEC 8-K index SIC %s (%s) carried forward from dated observation %s '
                                '(accepted %s, cap %dd).'
                                % (sic, entry['name'], obs['accession'], obs['accepted_at'], max_gap_days)
                            ),
                        },
                    )
                )
        else:  # point_only
            for obs in group:
                sic = obs['index_sic']
                entry = dictionary.by_code[('SEC-SIC', 'EDGAR-SIC', sic)]
                end_exclusive = (date.fromisoformat(obs['observation_date']) + timedelta(days=1)).isoformat()
                rows.append(
                    make_row(
                        uid,
                        idx,
                        ticker,
                        cik,
                        sic,
                        obs,
                        obs,
                        obs['observation_date'],
                        end_exclusive,
                        obs['accepted_at'],
                        {
                            'interval_interpolated': False,
                            'observation_count': 1,
                            'evidence': (
                                'SEC 8-K index SIC %s (%s) dated observation %s (accepted %s).'
                                % (sic, entry['name'], obs['accession'], obs['accepted_at'])
                            ),
                        },
                    )
                )

    rows.sort(key=lambda r: (r['array_index'], r['valid_from'], r['valid_to'], r['cik'], r['industry_code']))
    by_uid = defaultdict(list)
    for row in rows:
        if row['valid_to'] <= row['valid_from']:
            raise ValueError('Empty 8-K SEC-SIC validity interval for ' + row['stock_uid'])
        for other in by_uid[row['stock_uid']]:
            if overlaps(row, other):
                raise ValueError('Overlapping 8-K SEC-SIC membership intervals for ' + row['stock_uid'])
        by_uid[row['stock_uid']].append(row)
    return rows


def merge_memberships(existing_verified, edgar_members):
    """Append 8-K SEC-SIC memberships after asserting zero conflicting overlaps."""
    by_key = defaultdict(list)
    for row in existing_verified:
        key = (row['stock_uid'], row['industry_standard'], row['industry_version'])
        by_key[key].append(row)
    for row in edgar_members:
        key = (row['stock_uid'], row['industry_standard'], row['industry_version'])
        for other in by_key.get(key, ()):
            if overlaps(row, other) and row['industry_code'] != other['industry_code']:
                raise ValueError(
                    '8-K SEC-SIC conflicts with existing verified membership for %s (%s vs %s)'
                    % (row['stock_uid'], row['industry_code'], other['industry_code'])
                )
    return list(existing_verified) + list(edgar_members)


def build_artifact(filings_path, axis, dictionary, output, policy='bracketed_interpolation', max_gap_days=None):
    """Build an immutable, manifest-pinned 8-K SEC-SIC membership artifact."""
    if policy not in POLICIES:
        raise ValueError('Unknown 8-K SEC-SIC policy: ' + str(policy))
    if policy != 'point_only' and max_gap_days is None:
        max_gap_days = DEFAULT_MAX_GAP_DAYS[policy]
    filings_file = resolve_filings_file(filings_path)
    before_sha = digest_file(filings_file)
    observations, parse_stats = parse_observations(filings_file, axis, dictionary)
    after_sha = digest_file(filings_file)
    if after_sha != before_sha:
        raise ValueError(
            'filings_8k.jsonl changed while building 8-K SEC-SIC artifact; '
            'wait until collection pauses or copy a frozen snapshot first'
        )
    memberships = derive_memberships(observations, axis, dictionary, policy, max_gap_days)
    if not memberships:
        raise ValueError('No 8-K SEC-SIC memberships could be derived for ' + axis.dataset)

    manifest_file = filings_file.parent / 'filings_manifest.json'
    source_manifest_matches = None
    if manifest_file.exists():
        try:
            src_manifest = json.loads(manifest_file.read_text(encoding='utf-8-sig'))
            expected_sha = (src_manifest.get('files') or {}).get(filings_file.name)
            source_manifest_matches = (expected_sha == before_sha)
        except (OSError, json.JSONDecodeError):
            source_manifest_matches = False

    sics_per_stock = defaultdict(set)
    for obs in observations:
        sics_per_stock[obs['stock_uid']].add(obs['index_sic'])

    stats = dict(
        parse_stats,
        stocks=len(sics_per_stock),
        ciks=len({o['cik'] for o in observations}),
        unique_sics=len({o['index_sic'] for o in observations}),
        stocks_with_sic_changes=sum(len(v) > 1 for v in sics_per_stock.values()),
        membership_rows=len(memberships),
        interpolated_intervals=sum(bool(m.get('interval_interpolated')) for m in memberships),
    )

    with new_artifact(output) as directory:
        write_records(directory / 'observations.jsonl', observations)
        write_records(directory / 'industry_memberships.jsonl', memberships)
        manifest = {
            'schema_version': SCHEMA_VERSION,
            'kind': ARTIFACT_KIND,
            'created_at': now(),
            'dataset': axis.dataset,
            'stock_axis_hash': axis.stock_hash,
            'trading_dates_hash': axis.date_hash,
            'dictionary_sha256': dictionary.sha256,
            'dictionary_version': dictionary.manifest.get('version'),
            'policy': policy,
            'validity_basis': VALIDITY_BASIS[policy],
            'max_gap_days': max_gap_days,
            'retrospective_only': policy == 'bracketed_interpolation',
            'source_filings': str(filings_file),
            'source_filings_sha256': before_sha,
            'source_filings_bytes': filings_file.stat().st_size,
            'source_manifest_matches': source_manifest_matches,
            'stats': stats,
            'limitations': [
                'Uses SEC 8-K index-page filer SIC observations; SIC is a coarse 4-digit regulatory taxonomy.',
                'Does not extrapolate before a CIK first observation or after its last observation (bracketed_interpolation), and never interpolates across SIC changes.',
                'bracketed_interpolation uses the closing observation date and is restricted to retrospective runs only.',
            ],
            'source_code_sha256': digest_file(Path(__file__)),
            'files': file_manifest(directory),
        }
        write_json(directory / 'manifest.json', manifest)
    verify_artifact(output, axis=axis, dictionary=dictionary, expected_policy=policy, expected_max_gap_days=max_gap_days)
    return manifest


def verify_artifact(
    directory,
    axis=None,
    dictionary=None,
    expected_policy=None,
    expected_max_gap_days=None,
    manifest_name='manifest.json',
    prefix='',
):
    """Verify file hashes and independently replay membership derivation from observations."""
    directory = Path(directory)
    manifest = json.loads((directory / manifest_name).read_text(encoding='utf-8'))
    if manifest.get('kind') != ARTIFACT_KIND or manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Not a valid 8-K SEC-SIC membership artifact')
    policy = manifest.get('policy')
    if policy not in POLICIES or manifest.get('validity_basis') != VALIDITY_BASIS[policy]:
        raise ValueError('Invalid 8-K SEC-SIC artifact policy/validity_basis')
    if manifest.get('retrospective_only') != (policy == 'bracketed_interpolation'):
        raise ValueError('8-K SEC-SIC retrospective_only flag contradicts its policy')
    if expected_policy is not None and policy != expected_policy:
        raise ValueError('8-K SEC-SIC artifact policy differs from config: %s != %s' % (policy, expected_policy))
    if expected_max_gap_days is not None and policy != 'point_only' and manifest.get('max_gap_days') != expected_max_gap_days:
        raise ValueError('8-K SEC-SIC artifact max_gap_days differs from config')
    required = ('observations.jsonl', 'industry_memberships.jsonl')
    files = manifest.get('files', {})
    if not set(required) <= set(files) or any(Path(k).name != k for k in files):
        raise ValueError('8-K SEC-SIC artifact proof files are missing')
    verify_files(directory, {'files': {prefix + k: v for k, v in files.items()}}, required=[prefix + k for k in required])
    saved = read_records(directory / (prefix + 'industry_memberships.jsonl'))
    if axis is not None:
        if (
            manifest.get('dataset') != axis.dataset
            or manifest.get('stock_axis_hash') != axis.stock_hash
            or manifest.get('trading_dates_hash') != axis.date_hash
        ):
            raise ValueError('8-K SEC-SIC artifact dataset/axis mismatch')
    if dictionary is not None:
        if manifest.get('dictionary_sha256') != dictionary.sha256:
            raise ValueError('8-K SEC-SIC artifact dictionary SHA mismatch')
    if axis is not None and dictionary is not None:
        observations = read_records(directory / (prefix + 'observations.jsonl'))
        replayed = derive_memberships(observations, axis, dictionary, policy, manifest.get('max_gap_days'))
        if digest(replayed) != digest(saved):
            raise ValueError('8-K SEC-SIC memberships differ from independently replayed observations')
    return saved, manifest
