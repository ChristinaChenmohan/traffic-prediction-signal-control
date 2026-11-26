"""Reproducible SIT-PET interval audit; Python stdlib + installed pandas/numpy.

Run: python group_a/research/sitpet_week_validation/signals/audit_signals.py
Intervals are half-open. No state is carried across an uncovered gap.
"""
import collections
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
EVIDENCE = OUT.parents[1] / 'dataset_search_round2' / 'trajectory_evidence'
BEGIN = int(dt.datetime(2025, 5, 26, tzinfo=dt.timezone.utc).timestamp() * 1000)
END = BEGIN + 7 * 86400000
STEP = 900000
STATES = ['red', 'green', 'yellow', 'red-yellow', 'unknown', 'missing']


def iso(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).isoformat().replace('+00:00', 'Z')


def partition(rows, begin=BEGIN, end=END):
    """Sweep boundaries; same-state overlaps count once, conflicts -> unknown."""
    events = collections.defaultdict(collections.Counter)
    events[begin]; events[end]
    for a, b, state in rows:
        if b <= a or b <= begin or a >= end:
            continue
        a, b = max(a, begin), min(b, end)
        events[a][state] += 1
        events[b][state] -= 1
    active = collections.Counter()
    parts = []
    for t, nxt in zip(sorted(events), sorted(events)[1:]):
        active.update(events[t])
        present = {s for s, n in active.items() if n > 0}
        n = sum(n for n in active.values() if n > 0)
        label = 'missing' if not present else next(iter(present)) if len(present) == 1 else 'unknown'
        parts.append((t, nxt, label, n, len(present) > 1))
    return parts


def bin_partitions(parts, begin=BEGIN, end=END):
    n_bins, remainder = divmod(end - begin, STEP)
    assert not remainder
    binned = np.zeros((n_bins, len(STATES)), dtype=np.int64)
    overlap = np.zeros(n_bins, dtype=np.int64)
    conflict = np.zeros(n_bins, dtype=np.int64)
    for a, b, state, active, conflicting in parts:
        first = (a - begin) // STEP
        last = (b - 1 - begin) // STEP
        state_index = STATES.index(state)
        for k in range(first, last + 1):
            amount = min(b, begin + (k+1)*STEP) - max(a, begin + k*STEP)
            binned[k, state_index] += amount
            if active > 1:
                overlap[k] += amount
            if conflicting:
                conflict[k] += amount
    assert np.all(binned.sum(axis=1) == STEP)
    return binned, overlap, conflict


def self_check():
    p = partition([(-5, 5, 'red'), (3, 7, 'red'), (8, 12, 'unknown'),
                   (10, 14, 'green'), (16, 30, 'green')], 0, 20)
    sums = collections.Counter()
    for a, b, s, _, _ in p:
        sums[s] += b-a
    assert sums == {'red': 7, 'missing': 3, 'unknown': 4, 'green': 6}, sums
    assert sum(b-a for a,b,_,n,_ in p if n > 1) == 4
    assert sum(b-a for a,b,_,_,c in p if c) == 2
    assert sum(sums.values()) == 20
    # Half-open boundaries cannot make a phantom overlap.
    assert all(n == 1 for _,_,_,n,_ in partition([(0, 10, 'red'), (10, 20, 'green')], 0, 20))


def quantiles(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {'n': 0}
    result = {'n': len(a), 'mean_s': float(a.mean()), 'std_s': float(a.std()),
              **{name: float(np.quantile(a, q)) for name,q in [('min_s',0),('p01_s',.01),('p05_s',.05),('p50_s',.5),('p95_s',.95),('p99_s',.99),('max_s',1)]}}
    result['within_0_1s_of_integer_fraction'] = float((np.abs(a-np.rint(a)) <= .10000001).mean())
    rounded = collections.Counter(np.round(a, 1))
    result['top_duration_s_rounded_0_1'] = [[float(v),int(n)] for v,n in rounded.most_common(12)]
    return result


def main():
    self_check()
    archive = OUT / 'verified_signals.zip'
    assert archive.stat().st_size == 72354318
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    assert digest == '945c9ac0aabd696f43f7e896507b6f87', digest
    full = collections.defaultdict(lambda: {'rows':0,'min_start':None,'max_end':None,'negative':0,'zero':0,'null_start':0,'null_end':0,'states':collections.Counter(),'off_whole_second_start':0,'off_whole_second_end':0})
    selected=[]
    for chunk in pd.read_csv(OUT/'raw'/'signal_states.csv.gz', chunksize=500000):
        for group, g in chunk.groupby('signal_group_id', sort=False):
            d=full[group]; d['rows']+=len(g)
            lo,hi=int(g.start_timestamp_ms.min()),int(g.end_timestamp_ms.max())
            d['min_start']=lo if d['min_start'] is None else min(d['min_start'],lo)
            d['max_end']=hi if d['max_end'] is None else max(d['max_end'],hi)
            d['negative']+=int((g.end_timestamp_ms<g.start_timestamp_ms).sum())
            d['zero']+=int((g.end_timestamp_ms==g.start_timestamp_ms).sum())
            d['null_start']+=int(g.start_timestamp_ms.isna().sum())
            d['null_end']+=int(g.end_timestamp_ms.isna().sum())
            d['states'].update(g.signal_state.fillna('unknown'))
            d['off_whole_second_start']+=int((g.start_timestamp_ms%1000!=0).sum())
            d['off_whole_second_end']+=int((g.end_timestamp_ms%1000!=0).sum())
        mask=(chunk.start_timestamp_ms<END)&(chunk.end_timestamp_ms>BEGIN)
        selected.append(chunk.loc[mask].copy())
    week=pd.concat(selected,ignore_index=True)
    location_groups=set(pd.read_csv(OUT/'raw'/'signal_locations.csv.gz').signal_group_id)
    assert set(full)==location_groups and len(location_groups)==25
    week['signal_state']=week.signal_state.fillna('unknown').str.lower().replace({'redyellow':'red-yellow'})
    unexpected=set(week.signal_state)-set(STATES)
    assert not unexpected, unexpected
    week['duration_s']=(week.end_timestamp_ms-week.start_timestamp_ms)/1000
    week.to_csv(OUT/'week_intervals.csv.gz',index=False)
    coverage=[]; bins=[]; gaps=[]; runs=[]; durations=[]; trans=[]; group_audits={}; canonical={}
    for group in sorted(full, key=lambda x:int(x.split(':')[-1])):
        raw=week[week.signal_group_id==group]
        g=raw.sort_values(['start_timestamp_ms','end_timestamp_ms','signal_state'])
        triples=[(int(r.start_timestamp_ms),int(r.end_timestamp_ms),r.signal_state) for r in g.itertuples()]
        parts=partition(triples)
        binned, overlap, conflict = bin_partitions(parts)
        merged=[]
        for a,b,s,_,_ in parts:
            if merged and merged[-1][2]==s and merged[-1][1]==a:
                merged[-1]=(merged[-1][0],b,s)
            else:
                merged.append((a,b,s))
        canonical[group]=merged
        sums=binned.sum(axis=0)/1000
        long_known=np.zeros(672,dtype=np.int64)
        for a,b,s in merged:
            runs.append([group,iso(a),iso(b),s,(b-a)/1000])
            if s in ('missing','unknown'):
                gaps.append([group,iso(a),iso(b),s,(b-a)/1000])
            elif b-a>=86400000:
                for k in range((a-BEGIN)//STEP,(b-1-BEGIN)//STEP+1):
                    long_known[k]+=min(b,BEGIN+(k+1)*STEP)-max(a,BEGIN+k*STEP)
        for k in range(672):
            bins.append({'signal_group_id':group,'interval_start_utc':iso(BEGIN+k*STEP),'interval_end_utc':iso(BEGIN+(k+1)*STEP),
                         **{s.replace('-','')+'_s':binned[k,j]/1000 for j,s in enumerate(STATES)},
                         'covered_s':(STEP-binned[k,5])/1000,'known_s':(STEP-binned[k,5]-binned[k,4])/1000,
                         'overlap_s':overlap[k]/1000,'conflicting_overlap_s':conflict[k]/1000,
                         'known_state_run_ge_24h_s':long_known[k]/1000,
                         'green_fraction_window':binned[k,1]/STEP})
        same=raw.duplicated(['start_timestamp_ms','end_timestamp_ms','signal_state']).sum()
        deltas=g.start_timestamp_ms.to_numpy()[1:]-g.end_timestamp_ms.to_numpy()[:-1]
        # State-order results are descriptive. Pedestrians need not have amber states.
        transitions=collections.Counter()
        expected={('red','red-yellow'),('red-yellow','green'),('green','yellow'),('yellow','red')}
        for (a,b,s),(c,d,t) in zip(merged,merged[1:]):
            if s not in ('unknown','missing') and t not in ('unknown','missing') and b==c:
                transitions[(s,t)]+=1
        for (s,t),n in sorted(transitions.items()):
            trans.append([group,s,t,n,(s,t) in expected])
        duration_stats={}
        for state in ['yellow','red-yellow','unknown','red','green']:
            # Keep complete original intervals; clipped edge intervals excluded from duration distribution.
            complete=g[(g.signal_state==state)&(g.start_timestamp_ms>=BEGIN)&(g.end_timestamp_ms<=END)&(g.duration_s>0)]
            duration_stats[state]=quantiles(complete.duration_s)
            for r in complete.itertuples():
                if state in ('yellow','red-yellow'):
                    durations.append([group,state,int(r.start_timestamp_ms),iso(r.start_timestamp_ms),r.duration_s])
        d={'signal_group_id':group,'week_rows_intersecting':len(g),'first_original_start_utc':iso(int(g.start_timestamp_ms.min())),
           'last_original_end_utc':iso(int(g.end_timestamp_ms.max())),
           'rows_crossing_week_start':int((g.start_timestamp_ms<BEGIN).sum()),'rows_crossing_week_end':int((g.end_timestamp_ms>END).sum()),
           'negative_intervals':int((g.duration_s<0).sum()),'zero_intervals':int((g.duration_s==0).sum()),
           'duplicate_intervals':int(same),'input_out_of_order':bool(not raw.start_timestamp_ms.is_monotonic_increasing),
           'adjacent_raw_gap_count':int((deltas>0).sum()),'adjacent_raw_overlap_count':int((deltas<0).sum()),
           **{s.replace('-','')+'_s':float(sums[j]) for j,s in enumerate(STATES)},
           'covered_fraction':float(1-sums[5]/604800),'known_fraction':float(1-(sums[4]+sums[5])/604800),
           'unknown_fraction_window':float(sums[4]/604800),'missing_fraction_window':float(sums[5]/604800),
           'overlap_s':float(overlap.sum()/1000),'conflicting_overlap_s':float(conflict.sum()/1000),
           'max_missing_run_s':max([(b-a)/1000 for a,b,s in merged if s=='missing'] or [0]),
           'max_unknown_run_s':max([(b-a)/1000 for a,b,s in merged if s=='unknown'] or [0]),
           'max_known_run_s':max([(b-a)/1000 for a,b,s in merged if s not in ('unknown','missing')] or [0]),
           'known_state_run_ge_24h_s':float(long_known.sum()/1000),
           'bins_with_missing':int((binned[:,5]>0).sum()),'bins_with_unknown':int((binned[:,4]>0).sum()),
           'complete_known_bins':int(((binned[:,4]+binned[:,5])==0).sum())}
        coverage.append(d)
        group_audits[group]={'week':d,'duration_distributions_s':duration_stats,
                             'known_adjacent_transitions':{s+' -> '+t:n for (s,t),n in transitions.items()},
                             'full_archive':full[group]}
    pd.DataFrame(bins).to_csv(OUT/'signal_15min.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    wide=pd.DataFrame(bins).pivot(index='interval_start_utc',columns='signal_group_id',values='known_s')
    mask=pd.DataFrame(index=wide.index)
    for leg,group in [('west','30:63:1'),('east','30:63:3'),('north','30:63:7'),('south','30:63:4')]:
        mask[leg+'_representative_known_fraction']=wide[group]/900
    mask['four_representatives_known_ge_95pct']=mask.ge(.95).all(axis=1)
    mask['six_official_vehicle_groups_known_ge_95pct']=wide[['30:63:'+str(i) for i in [1,3,4,5,7,8]]].ge(855).all(axis=1)
    mask['mapping_is_all_movements_complete']=False
    longwide=pd.DataFrame(bins).pivot(index='interval_start_utc',columns='signal_group_id',values='known_state_run_ge_24h_s')
    mask['any_six_official_vehicle_group_in_known_run_ge_24h']=longwide[['30:63:'+str(i) for i in [1,3,4,5,7,8]]].gt(0).any(axis=1)
    mask.to_csv(OUT/'signal_quality_mask_15min.csv')
    agreements=[]
    for gi,a in enumerate(canonical):
        for b in list(canonical)[gi+1:]:
            i=j=0; equal=both=0
            ra,rb=canonical[a],canonical[b]
            while i<len(ra) and j<len(rb):
                x,y=max(ra[i][0],rb[j][0]),min(ra[i][1],rb[j][1])
                if y>x and ra[i][2] not in ('unknown','missing') and rb[j][2] not in ('unknown','missing'):
                    both+=y-x
                    if ra[i][2]==rb[j][2]: equal+=y-x
                ea,eb=ra[i][1],rb[j][1]
                if ea<=eb: i+=1
                if eb<=ea: j+=1
            agreements.append([a,b,both/1000,equal/1000,equal/both if both else None])
    pd.DataFrame(agreements,columns=['signal_a','signal_b','both_known_s','same_known_state_s','agreement_fraction_both_known']).to_csv(OUT/'pairwise_state_agreement.csv',index=False)
    for filename,rows,columns in [('unknown_missing_runs.csv',gaps,['signal_group_id','start_utc','end_utc','state','duration_s']),
                                  ('canonical_state_runs.csv.gz',runs,['signal_group_id','start_utc','end_utc','signal_state','duration_s']),
                                  ('amber_intervals.csv.gz',durations,['signal_group_id','signal_state','start_timestamp_ms','start_utc','duration_s']),
                                  ('state_transitions.csv',trans,['signal_group_id','from_state','to_state','count','matches_regular_four_state_sequence'])]:
        pd.DataFrame(rows,columns=columns).to_csv(OUT/filename,index=False)
    audit={'window_start_utc':iso(BEGIN),'window_end_exclusive_utc':iso(END),'expected_bins_per_group':672,
           'group_count':len(full),'week_rows':len(week),'bin_rows':len(bins),'archive_file':archive.name,'archive_md5':digest,
           'source':'https://zenodo.org/records/19231310','source_download':'https://zenodo.org/api/records/19231310/files/signals.zip/content',
           'semantics':{'interval':'[start,end)','duration':'(end_timestamp_ms-start_timestamp_ms)/1000; no source duration column',
                        'unknown':'explicit unknown and conflicting overlaps; never red',
                        'missing':'no interval covers timestamp; never forward-filled',
                        'union':'same-state overlap once; multiple different states conservatively unknown',
                        'duration_distribution':'unclipped original intervals fully inside week only',
                        'feature_leakage':'green_s in [t,t+15min) is a realized target/context, unavailable at origin t; lag for predictors'},
           'synthetic_self_check':'passed: clipping, same-state overlap, conflict, unknown vs missing, half-open edges',
           'groups':group_audits}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'groups':len(full),'week_rows':len(week),'bins':len(bins),'self_check':'passed'},ensure_ascii=False))
    print(pd.DataFrame(coverage)[['signal_group_id','unknown_s','missing_s','overlap_s','max_unknown_run_s','complete_known_bins']].to_string(index=False))


if __name__=='__main__':
    main()
