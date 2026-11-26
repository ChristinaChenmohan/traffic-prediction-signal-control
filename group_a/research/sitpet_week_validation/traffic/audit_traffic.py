"""Stream SIT-PET partitions once; cache per-track summaries and observed cycles.

Run --selfcheck, --process FILE [FILE ...], then --finalize after all eight
partitions are cached. No trajectory stitching or claimed arrival ground truth.
"""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EVIDENCE = ROOT / 'group_a/research/dataset_search_round2/trajectory_evidence'
LAYOUT = ROOT / 'data/raw/sitpet/layout'
CACHE = HERE / 'daily'
START = int(pd.Timestamp('2025-05-26', tz='UTC').timestamp() * 1000)
END = int(pd.Timestamp('2025-06-02', tz='UTC').timestamp() * 1000)
BIN = 900000
CLASSES = ['vehicle', 'two-wheeler', 'pedestrian', 'misc', 'other']
ARMS = ['north', 'east', 'south', 'west']
FEATURES = json.loads((LAYOUT / 'movement_relation_geofences.geojson').read_text())['features']
ZONES = {f['properties']['name']: np.array(f['geometry']['coordinates'][0])
         for f in FEATURES if f['properties']['name'].endswith(('_in', '_out'))}
# Use the actual publication selection polygon; centre field is an alias.
CENTRE = np.array(json.loads((LAYOUT/'track_selection_polygon.geojson').read_text())
                  ['features'][0]['geometry']['coordinates'][0])


def contains(x, y, poly):
    """Same even-odd ray casting as the previous day audit; boundary not special."""
    inside = np.zeros(len(x), bool)
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, axis=0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2-x1)*(y-y1)/(y2-y1)+x1)
    return inside


def merge_stats(frames):
    d = pd.concat(frames)
    rules = {c: ('min' if c.endswith('_first_ms') else 'max' if c.endswith('_last_ms')
                 else 'first' if c in ['first_lon', 'first_lat'] else 'last'
                 if c in ['last_lon', 'last_lat'] else 'sum') for c in d.columns}
    return d.groupby(level=0, sort=False).agg(rules)


def process(path, chunksize=300000):
    CACHE.mkdir(parents=True, exist_ok=True)
    day = path.name.removeprefix('tracks_').removesuffix('.csv.gz')
    meta_file = CACHE / f'{day}.json'
    signature = {'size': path.stat().st_size, 'pipeline_version': '1.1',
                 'zones_sha256': hashlib.sha256((LAYOUT/'movement_relation_geofences.geojson').read_bytes()
                                               +(LAYOUT/'track_selection_polygon.geojson').read_bytes()).hexdigest()}
    if meta_file.exists() and json.loads(meta_file.read_text()).get('signature') == signature:
        print('cached', day, flush=True)
        return
    frames, times, rows, classes, statuses = [], [], 0, {}, {}
    for c in pd.read_csv(path, chunksize=chunksize, usecols=[
            'object_id', 'timestamp_ms', 'lon_deg', 'lat_deg', 'tracking_status', 'object_class']):
        rows += len(c)
        for col, target in [('object_class', classes), ('tracking_status', statuses)]:
            for key, n in c[col].fillna('null').value_counts().items():
                target[str(key)] = target.get(str(key), 0) + int(n)
        times.append(c.timestamp_ms.unique())
        s = c.groupby('object_id', sort=False).timestamp_ms.agg(['min', 'max', 'size'])
        s.columns = ['raw_first_ms', 'raw_last_ms', 'raw_points']
        t = c[c.tracking_status.eq('TRACKING')].copy()
        g = t.groupby('object_id', sort=False)
        ts = g.timestamp_ms.agg(['min', 'max', 'size'])
        ts.columns = ['tracking_first_ms', 'tracking_last_ms', 'tracking_points']
        s = s.join(ts)
        endpoints = g[['lon_deg', 'lat_deg']].first().rename(columns={'lon_deg':'first_lon', 'lat_deg':'first_lat'})
        s = s.join(endpoints).join(g[['lon_deg', 'lat_deg']].last().rename(columns={'lon_deg':'last_lon', 'lat_deg':'last_lat'}))
        labels = t.object_class.where(t.object_class.isin(CLASSES[:-1]), 'other')
        ct = pd.crosstab(t.object_id, labels).reindex(columns=CLASSES, fill_value=0)
        ct.columns = ['class_' + name for name in CLASSES]
        s = s.join(ct)
        x, y = t.lon_deg.to_numpy(), t.lat_deg.to_numpy()
        for name, poly in {**ZONES, 'centre_proxy': CENTRE}.items():
            mask = contains(x, y, poly)
            h = t.loc[mask]
            hs = h.groupby('object_id', sort=False).timestamp_ms.agg(['min', 'max', 'size'])
            hs.columns = [name+'_first_ms', name+'_last_ms', name+'_points']
            s = s.join(hs)
            if name != 'centre_proxy':
                legacy = h[h.object_class.eq('vehicle')].groupby('object_id').timestamp_ms.agg(['min','max'])
                legacy.columns = ['legacy_'+name+'_first_ms', 'legacy_'+name+'_last_ms']
                s = s.join(legacy)
        frames.append(s)
        print(day, 'rows', rows, flush=True)
    result = merge_stats(frames)
    countcols = [c for c in result if c.endswith('_points') or c.startswith('class_')]
    result[countcols] = result[countcols].fillna(0).astype('int64')
    result.to_csv(CACHE / f'{day}.csv.gz', index_label='object_id')
    cycles = np.unique(np.concatenate(times))
    np.save(CACHE / f'{day}_cycles.npy', cycles)
    meta = {'date': day, 'signature': signature, 'raw_rows': rows, 'unique_ids': len(result),
            'first_ms': int(cycles[0]), 'last_ms': int(cycles[-1]), 'distinct_observed_cycles': len(cycles),
            'classes': classes, 'statuses': statuses, 'source': str(path)}
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print('finished', day, len(result), flush=True)


def classify(s):
    s = s.copy()
    countcols = ['class_' + c for c in CLASSES]
    counts = s[countcols].fillna(0)
    s['dominant_class'] = counts.idxmax(axis=1).str.replace('^class_', '', regex=True)
    s['class_stability'] = counts.max(axis=1) / s.tracking_points.replace(0, np.nan)
    s['majority_class'] = s.dominant_class.where(s.class_stability.gt(.5), 'unclassified')
    s['class_changed'] = counts.gt(0).sum(axis=1).gt(1)
    ins = s[[a+'_in_first_ms' for a in ARMS]]
    outs = s[[a+'_out_last_ms' for a in ARMS]]
    # Fill sentinel before idxmin/idxmax so no-hit tracks keep an empty label.
    s['first_in_ms'] = ins.min(axis=1)
    s['last_out_ms'] = outs.max(axis=1)
    s['first_in'] = ins.fillna(np.inf).idxmin(axis=1).str.replace('_first_ms$', '', regex=True).where(s.first_in_ms.notna(), '')
    s['last_out'] = outs.fillna(-np.inf).idxmax(axis=1).str.replace('_last_ms$', '', regex=True).where(s.last_out_ms.notna(), '')
    s['in_zones_n'] = ins.notna().sum(axis=1)
    s['out_zones_n'] = outs.notna().sum(axis=1)
    s['multi_in'] = s.in_zones_n.gt(1)
    s['same_arm'] = s.first_in.str.replace('_in$', '', regex=True).eq(s.last_out.str.replace('_out$', '', regex=True)) & s.first_in.ne('') & s.last_out.ne('')
    s['out_after_in'] = s.last_out_ms.gt(s.first_in_ms)
    s['paired_different_arm'] = s.first_in.ne('') & s.last_out.ne('') & s.out_after_in & ~s.same_arm
    s['duration_s'] = (s.tracking_last_ms-s.tracking_first_ms)/1000
    s['central_first_ms'] = s.centre_proxy_first_ms
    s['central_last_ms'] = s.centre_proxy_last_ms
    s['first_in_to_central_first_s'] = (s.central_first_ms-s.first_in_ms)/1000
    s['first_in_to_last_out_s'] = (s.last_out_ms-s.first_in_ms)/1000
    s['offline_track_available_ms'] = s.raw_last_ms
    s['sensitivity_2s_10points'] = s.duration_s.ge(2) & s.tracking_points.ge(10)
    s['target_first_in'] = s.first_in_ms.ge(START) & s.first_in_ms.lt(END)
    s['vehicle_proxy'] = s.majority_class.eq('vehicle') & s.target_first_in
    s['visited_zones'] = [','.join(z for z in ZONES if pd.notna(row[z+'_first_ms'])) for _,row in s.iterrows()]
    return s


def observed_coverage(cycles, start=START, end=END, output=HERE, widths=(BIN, 3600000, 86400000)):
    cycles = np.unique(cycles)
    # Keep cycles outside the window for edge-gap clipping, then crop intervals.
    left, right = cycles[:-1], cycles[1:]
    gaps = right-left
    masks = (right > start) & (left < end) & (gaps > 1000)
    gap_table = pd.DataFrame({'previous_cycle_ms':left[masks], 'next_cycle_ms':right[masks], 'gap_ms':gaps[masks]})
    inside = cycles[np.searchsorted(cycles, start):np.searchsorted(cycles, end)]
    leading_censored = not len(cycles) or cycles[0] > start
    trailing_censored = not len(cycles) or cycles[-1] < end
    # Censoring is not an observed pair of processing cycles. Keep it separate.
    edges=[]
    if leading_censored:
        edges.append(('leading',start,int(inside[0]) if len(inside) else end))
    if trailing_censored:
        edges.append(('trailing',int(inside[-1]) if len(inside) else start,end))
    if output is not None:
        pd.DataFrame(edges,columns=['edge','start_ms','end_ms']).to_csv(output/'coverage_edge_censoring.csv',index=False)
    summaries = []
    labels = {BIN:'15min', 3600000:'hourly', 86400000:'daily'}
    for width in widths:
        n = (end-start)//width
        edges_ms = start + np.arange(n+1, dtype=np.int64)*width
        rows = pd.DataFrame({'start_ms':edges_ms[:-1], 'end_ms':edges_ms[1:]})
        boundary_indices = np.searchsorted(inside, edges_ms)
        counts = np.diff(boundary_indices)
        has_cycles = counts > 0
        rows['observed_cycles'] = counts
        rows.loc[has_cycles, 'first_cycle_ms'] = inside[boundary_indices[:-1][has_cycles]]
        rows.loc[has_cycles, 'last_cycle_ms'] = inside[boundary_indices[1:][has_cycles]-1]
        if has_cycles.all():
            rows[['first_cycle_ms','last_cycle_ms']] = rows[['first_cycle_ms','last_cycle_ms']].astype('int64')
        rows['edge_censored_span_ms'] = 0
        for _,lo,hi in edges:
            # Even a short unbracketed tail is conservatively invalid for targets.
            rows['edge_censored_span_ms'] += np.maximum(0,np.minimum(rows.end_ms,hi)-np.maximum(rows.start_ms,lo))
        for threshold in [1000,10000,60000]:
            selected = gap_table[gap_table.gap_ms.gt(threshold)]
            numbers = np.zeros(n, dtype=np.int64)
            missing = np.zeros(n, dtype=np.int64)
            for l,r in selected[['previous_cycle_ms','next_cycle_ms']].itertuples(index=False,name=None):
                lo,hi = max(int(l),start),min(int(r),end)
                b0,b1 = (lo-start)//width, min(n-1,(hi-start)//width)
                for b in range(b0,b1+1):
                    overlap = min(hi,start+(b+1)*width)-max(lo,start+b*width)
                    if overlap > 0:
                        numbers[b] += 1
                        missing[b] += overlap
            rows[f'gaps_gt_{threshold//1000}s'] = numbers
            rows[f'gap_span_ms_gt_{threshold//1000}s'] = missing
        rows['coverage_status'] = np.where(rows.observed_cycles.eq(0),'missing',np.where(rows.gap_span_ms_gt_1s.gt(0)|rows.edge_censored_span_ms.gt(0),'partial','observed_no_gap_gt1s'))
        rows['start_utc'] = pd.to_datetime(rows.start_ms,unit='ms',utc=True)
        if output is not None:
            rows.to_csv(output / f'coverage_{labels[width]}.csv', index=False)
        summaries.append(rows)
    if output is not None:
        gap_table.to_csv(output/'cycle_gaps_gt1s.csv',index=False)
    return summaries, gap_table


def legacy_audit(s):
    ins = s[['legacy_'+a+'_in_first_ms' for a in ARMS]]
    outs = s[['legacy_'+a+'_out_last_ms' for a in ARMS]]
    i = ins.fillna(np.inf).idxmin(axis=1).str.replace('^legacy_', '', regex=True).str.replace('_first_ms$', '', regex=True)
    o = outs.fillna(-np.inf).idxmax(axis=1).str.replace('^legacy_', '', regex=True).str.replace('_last_ms$', '', regex=True)
    pair = pd.DataFrame({'in':i,'out':o})[outs.max(axis=1).gt(ins.min(axis=1))]
    return {'zone_ids':{z:int(s['legacy_'+z+'_first_ms'].notna().sum()) for z in ZONES},
            'pairs':len(pair), 'matrix':pd.crosstab(pair['in'],pair['out']).to_dict(orient='index')}


def fragment_candidates(week):
    """Endpoint proximity screen only: different ids, 0<gap<=1s, <=2m."""
    v=week[week.majority_class.eq('vehicle')&week.tracking_points.gt(0)]
    starts=v.sort_values('tracking_first_ms')
    st=starts.tracking_first_ms.to_numpy()
    sid=starts.index.to_numpy()
    sx=starts.first_lon.to_numpy()
    sy=starts.first_lat.to_numpy()
    meters_x=111320*np.cos(np.deg2rad(47.8097))
    pairs=[]
    for oid,t,x,y in v[['tracking_last_ms','last_lon','last_lat']].itertuples():
        lo,hi=np.searchsorted(st,[t,t+1000],side='right')
        if lo==hi:continue
        distance=np.hypot((sx[lo:hi]-x)*meters_x,(sy[lo:hi]-y)*111320)
        for j in np.flatnonzero((distance<=2)&(sid[lo:hi]!=oid)):
            k=lo+j
            pairs.append((oid,int(sid[k]),int(st[k]-t),float(distance[j])))
    result=pd.DataFrame(pairs,columns=['ending_id','starting_id','gap_ms','endpoint_distance_m'])
    result.to_csv(HERE/'candidate_fragment_endpoints.csv',index=False)
    return {'endpoint_rule':'Different majority-vehicle IDs; 0<next start minus prior end<=1000ms; endpoint distance<=2m; local equirectangular distance. These are candidate relationships, not duplicate proof, and are never merged.',
            'candidate_pairs':len(result),'ids_in_candidates':len(set(result.ending_id)|set(result.starting_id))}


def write_findings(audit, flow, v):
    lines=['# SIT-PET 连续一周四进口离线计数审计', '',
           '## 结论与口径', '',
           '目标窗口为 UTC 2025-05-26 00:00（含）至 2025-06-02 00:00（不含）；5月25日文件仅补跨午夜轨迹。完整读取8个daily分区，按同一object_id合并跨块、跨分区摘要。没有把不同ID拼成车辆。', '',
           f"主要口径获得 **{len(v):,} 个进口首触车辆ID代理**；严格异臂出口配对获得 **{audit['vehicle_paired_different_arm_total']:,} 个ID**。这检验四个进口的可观测通过轨迹，并非全部到达车辆的真值。", '',
           '| 进口 | 首触ID代理 | 严格异臂配对 | 配对比首触少 |', '|---|---:|---:|---:|']
    for a in ARMS:
        n=audit['vehicle_first_touch_by_arm'][a]; p=audit['vehicle_paired_different_arm_by_arm'][a]
        lines.append(f'| {a} | {n:,} | {p:,} | {n-p:,} ({(n-p)/n:.2%}) |' if n else f'| {a} | 0 | {p} | — |')
    lines += ['',
              '首触代理定义：只用TRACKING状态点；用完整已读轨迹中TRACKING点的类别严格过半（>50%）确认vehicle；在四个官方_in围栏中选最早触碰；每ID只计一次，并按首次触碰时间归15分钟。类别并列或未过半均为unclassified。四进口同刻并列时按north/east/south/west固定顺序，所有多进口轨迹仍保留标记。', '',
              '严格异臂配对再要求：存在_out触碰，取最晚出口触碰时间，必须晚于最早进口触碰，且进出不同臂。此定义有意保留多进口标记；不等于“干净且真实完整”的轨迹。因为需出口确认，它可能排除合法但出口未观测完整的车辆，因此仅作敏感性对照。', '',
              '## 覆盖、缺口和零值', '',
              f"周内共有 {audit['observed_cycles_in_window']:,} 个不同原始timestamp。先跨所有对象和分区取distinct timestamp再按时间排序，避免object_id排序制造假缺口。相邻可观测周期间隔>1秒、>10秒、>60秒分别为 {audit['cycle_gap_counts']['gt_1s']:,}、{audit['cycle_gap_counts']['gt_10s']:,}、{audit['cycle_gap_counts']['gt_60s']:,}，最大 {audit['largest_cycle_gap_ms']/1000:,.3f} 秒。", '',
              f"672个15分钟bin的覆盖状态：{json.dumps(audit['coverage_bin_status_counts'],ensure_ascii=False)}。", '',
              '预先固定可用目标规则：只有存在原始周期、没有>1秒相邻周期间隔相交、也没有无法在窗口外找到周期包围的周首/周尾截尾跨度时，valid_target才为True。missing/partial行的*_target_*目标列写NA；原始*_first_touch、*_paired_different_arm与all_first_touch_proxy_count保留原始代理值供审计，不能直接充当可用训练目标。', '',
              f"672个bin中严格可用目标为 {audit['valid_target_15min_bins']:,} 个；与未包围的周边界截尾相交的bin为 {audit['coverage_edge_censored_bin_count']:,} 个。coverage_edge_censoring.csv单独列截尾跨度，不把它伪装成两个真实processing cycle之间的间隔。", '',
              'coverage_status=missing表示整个bin没有任何原始对象timestamp，不能填作交通零值；partial表示bin与>1秒周期间隔或未包围的窗口边界相交；observed_no_gap_gt1s表示未发现上述问题。zero_interpretation进一步区分观测零代理、带缺口零代理和缺失。gap_span_ms为相邻可观测时间之间的间隔跨度，不是已证实停机时长；无对象时的空处理周期不会出现在tracks中，因而这些缺口也可能来自现场无对象。即使“观测零代理”也不宣称真实零到达。', '',
              '## 不稳定轨迹和敏感性', '',
              f"首触代理中，多进口 {audit['vehicle_proxy_flags']['multi_in']:,}、同臂进出 {audit['vehicle_proxy_flags']['same_arm']:,}、无出口 {audit['vehicle_proxy_no_out']:,}、有出口但未晚于进口 {audit['vehicle_proxy_out_not_after_in']:,}、TRACKING点类别发生变化 {audit['vehicle_proxy_flags']['class_changed']:,}。这些标记可重叠。", '',
              f"首触代理中，没有TRACKING点触碰官方selection polygon的ID为 {audit['vehicle_proxy_no_centre_hit']:,}，selection首次触碰早于进口的ID为 {audit['vehicle_proxy_central_before_in']:,}，时长>300秒的ID为 {audit['vehicle_proxy_duration_gt300s']:,}。central_first/last字段指官方track_selection_polygon，并不代表路口几何中心点到达；若出现反序，不把延迟强行置零。", '',
              f"将‘时长>=2秒且TRACKING点>=10’作为过滤对照后，首触代理留下 {audit['vehicle_proxy_flags']['sensitivity_2s_10points']:,} 个。阈值不是车辆真假的判据，原始口径全部保留。", '',
              f"周内有进口首触但类别未过半的ID为 {audit['first_in_unclassified_target']:,}，其中vehicle只是最高票但未过半的ID为 {audit['first_in_vehicle_dominant_not_majority']:,}。周内多数vehicle但完全没有进口触碰的ID为 {audit['week_majority_vehicle_without_in']:,}，不会硬分到任一进口。", '',
              f"改以官方selection首次触碰时间分箱（仍要求有进口的多数vehicle），得到 {audit['vehicle_central_first_sensitivity_total']:,} 个；与进口首触归箱在 {audit['central_vs_in_15min_bins_different']:,}/672个bin的总量不同，bin差值绝对值之和为 {audit['central_vs_in_15min_total_abs_difference']:,}。这同时包含周边界成员变化和15分钟边界移动，不能解读为计数误差率。", '',
              f"端点粗筛：不同多数vehicle ID、结束到开始间隔(0,1秒]、端点距离<=2米，找到 {audit['candidate_fragment_screen']['candidate_pairs']:,} 对候选关系，涉及 {audit['candidate_fragment_screen']['ids_in_candidates']:,} 个ID。相邻真实车辆、误检也可能满足；候选不是重复证明，结果没有去重、没有拼接。", '',
              '## 离线标签与使用限制', '',
              '数据发布本身筛选触碰官方selection polygon的轨迹，未穿越或未被稳定跟踪的到达车辆不一定存在。完整轨迹多数类别、出口配对及发布筛选都可能使用进口首触之后的信息。offline_track_available_ms=原始轨迹最后时间只是这些离线信息最早可用时间的下界，尚未包含发布/处理延迟；不能把first_in_ms当作实时可知标签时间。', '',
              '这周包含5月29日奥地利公共假日及周末；假日低流量应结合周期覆盖判断，不能只因文件小就当作数据损坏，也不能称为典型普通工作周。', '',
              f"June1独立复核旧逐行vehicle口径：8个围栏数量完全复现={audit['june1_legacy_reproduction']['matches_old_zone_counts']}；旧时序配对 {audit['june1_legacy_reproduction']['pairs']:,} 个，完全复现={audit['june1_legacy_reproduction']['matches_old_pairs']}。旧口径允许类标签逐行切换且不排同臂，因此与本次多数vehicle及严格异臂数不同。", '',
              '## 文件与复现', '',
              '- flow_15min.csv：672个完整bin、四进口首触/严格配对/阈值过滤/selection首触对照与覆盖状态。',
              '- track_summary.csv：周窗口重叠轨迹的原始/稳定起止时间、TRACKING点数、类别票数及稳定度、各zone触碰起止及点数、first_in/last_out、visited_zones、central起止、延迟与全部标记。',
              '- vehicle_first_touch_ids.csv：全部首触车辆ID及其时间和配对标记。',
              '- coverage_15min/hourly/daily.csv、cycle_gaps_gt1s.csv：按distinct timestamp计算的覆盖与间隔。',
              '- candidate_fragment_endpoints.csv：只作风险筛查的端点候选关系。',
              '- audit.json、daily/：汇总证据及可复用逐日缓存；daily覆盖原始文件全文，包含周外缓冲，flow与track_summary已按目标窗处理。', '',
              '```powershell',
              'python group_a/research/sitpet_week_validation/traffic/audit_traffic.py --selfcheck',
              'python group_a/research/sitpet_week_validation/traffic/audit_traffic.py --process group_a/research/sitpet_week_validation/raw/tracks_YYYY-MM-DD.csv.gz',
              'python group_a/research/sitpet_week_validation/traffic/audit_traffic.py --finalize',
              '```', '']
    (HERE/'traffic_findings.md').write_text('\n'.join(lines),encoding='utf-8')


def finalize():
    days = pd.date_range('2025-05-25','2025-06-01').strftime('%Y-%m-%d').tolist()
    missing = [d for d in days if not (CACHE/f'{d}.json').exists()]
    if missing:
        raise SystemExit('Missing cached partitions: '+','.join(missing))
    raw = [pd.read_csv(CACHE/f'{d}.csv.gz',index_col='object_id') for d in days]
    s = classify(merge_stats(raw))
    cycles = np.concatenate([np.load(CACHE/f'{d}_cycles.npy') for d in days])
    coverage, gaps = observed_coverage(cycles)
    # Retain all tracks overlapping the target week, including no in-zone hits.
    week = s[s.raw_last_ms.ge(START)&s.raw_first_ms.lt(END)]
    week.to_csv(HERE/'track_summary.csv',index_label='object_id')
    fragments=fragment_candidates(week)
    v = s[s.vehicle_proxy]
    v[['first_in','first_in_ms','last_out','last_out_ms','paired_different_arm','multi_in','same_arm',
       'class_stability','duration_s','tracking_points','central_first_ms','central_last_ms',
       'sensitivity_2s_10points','offline_track_available_ms']].to_csv(HERE/'vehicle_first_touch_ids.csv',index_label='object_id')
    flow = coverage[0].copy()
    for arm in ARMS:
        chosen = v[v.first_in.eq(arm+'_in')]
        for suffix, condition in [('first_touch',pd.Series(True,index=chosen.index)),
                                  ('paired_different_arm',chosen.paired_different_arm),
                                  ('sensitivity_2s_10points',chosen.sensitivity_2s_10points),
                                  ('paired_filtered',chosen.paired_different_arm&chosen.sensitivity_2s_10points)]:
            bins = ((chosen.loc[condition,'first_in_ms']-START)//BIN).astype(int).value_counts()
            flow[arm+'_'+suffix] = bins.reindex(range(672),fill_value=0).to_numpy()
    flow['all_first_touch'] = flow[[a+'_first_touch' for a in ARMS]].sum(axis=1)
    flow['all_paired_different_arm'] = flow[[a+'_paired_different_arm' for a in ARMS]].sum(axis=1)
    central = s[s.majority_class.eq('vehicle')&s.first_in.ne('')&s.central_first_ms.ge(START)&s.central_first_ms.lt(END)]
    for arm in ARMS:
        bins = ((central.loc[central.first_in.eq(arm+'_in'),'central_first_ms']-START)//BIN).astype(int).value_counts()
        flow[arm+'_central_first_sensitivity'] = bins.reindex(range(672),fill_value=0).to_numpy()
    flow['all_central_first_sensitivity'] = flow[[a+'_central_first_sensitivity' for a in ARMS]].sum(axis=1)
    flow['central_minus_in_first'] = flow.all_central_first_sensitivity-flow.all_first_touch
    flow['zero_interpretation'] = np.where(flow.all_first_touch.ne(0),'positive_proxy',np.where(flow.coverage_status.eq('missing'),'missing_not_zero',np.where(flow.coverage_status.eq('partial'),'zero_with_coverage_gap','observed_zero_proxy')))
    flow['valid_target'] = flow.coverage_status.eq('observed_no_gap_gt1s')
    for arm in ARMS:
        flow[arm+'_target_first_touch'] = flow[arm+'_first_touch'].where(flow.valid_target).astype('Int64')
        flow[arm+'_target_paired_different_arm'] = flow[arm+'_paired_different_arm'].where(flow.valid_target).astype('Int64')
    flow['all_first_touch_proxy_count'] = flow.all_first_touch
    flow['all_target_first_touch'] = flow.all_first_touch.where(flow.valid_target).astype('Int64')
    flow['all_target_paired_different_arm'] = flow.all_paired_different_arm.where(flow.valid_target).astype('Int64')
    flow.to_csv(HERE/'flow_15min.csv',index=False)
    counts = {a:int(v.first_in.eq(a+'_in').sum()) for a in ARMS}
    paired = {a:int((v.first_in.eq(a+'_in')&v.paired_different_arm).sum()) for a in ARMS}
    june = legacy_audit(raw[-1])
    old = json.loads((EVIDENCE/'sample_day_audit.json').read_text())
    june['matches_old_zone_counts'] = june['zone_ids'] == old['vehicle_TRACKING_ids_touching_each_zone']
    june['matches_old_pairs'] = june['pairs'] == old['complete_pair_track_ids']
    ids_per_day = pd.concat([pd.Series(d,index=f.index) for d,f in zip(days,raw)])
    multi_partition_ids = int(ids_per_day.groupby(level=0).nunique().gt(1).sum())
    audit = {'window_utc':['2025-05-26T00:00:00Z','2025-06-02T00:00:00Z'],
             'partitions':[json.loads((CACHE/f'{d}.json').read_text()) for d in days],
             'track_ids_overlapping_week':len(week), 'all_unique_track_ids_read':len(s),
             'ids_present_in_multiple_partitions':multi_partition_ids,
             'vehicle_first_touch_by_arm':counts,'vehicle_first_touch_total':len(v),
             'vehicle_paired_different_arm_by_arm':paired,'vehicle_paired_different_arm_total':int(v.paired_different_arm.sum()),
             'vehicle_central_first_sensitivity_total':len(central),
             'central_vs_in_15min_total_abs_difference':int(flow.central_minus_in_first.abs().sum()),
             'central_vs_in_15min_bins_different':int(flow.central_minus_in_first.ne(0).sum()),
             'vehicle_proxy_central_before_in':int(v.first_in_to_central_first_s.lt(0).sum()),
             'vehicle_proxy_flags':{k:int(v[k].sum()) for k in ['multi_in','same_arm','out_after_in','class_changed','sensitivity_2s_10points']},
             'vehicle_proxy_no_out':int(v.last_out.eq('').sum()),
             'vehicle_proxy_out_not_after_in':int((v.last_out.ne('')&~v.out_after_in).sum()),
             'vehicle_proxy_no_centre_hit':int(v.centre_proxy_points.eq(0).sum()),
             'vehicle_proxy_duration_gt300s':int(v.duration_s.gt(300).sum()),
             'vehicle_proxy_duration_s_quantiles':v.duration_s.quantile([0,.01,.1,.5,.9,.99,1]).to_dict(),
             'vehicle_proxy_class_stability_quantiles':v.class_stability.quantile([0,.01,.1,.5,.9,.99,1]).to_dict(),
             'week_majority_vehicle_without_in':int((week.majority_class.eq('vehicle')&week.first_in.eq('')).sum()),
             'candidate_fragment_screen':fragments,
             'week_no_tracking_ids':int(week.tracking_points.eq(0).sum()),
             'week_majority_class_counts':week.majority_class.value_counts().to_dict(),
             'first_in_any_class_target':int(s.target_first_in.sum()),
             'first_in_unclassified_target':int((s.target_first_in&s.majority_class.eq('unclassified')).sum()),
             'first_in_vehicle_dominant_not_majority':int((s.target_first_in&s.dominant_class.eq('vehicle')&~s.majority_class.eq('vehicle')).sum()),
             'observed_cycles_in_window':int(coverage[0].observed_cycles.sum()),
             'cycle_gap_counts':{f'gt_{x}s':int(gaps.gap_ms.gt(x*1000).sum()) for x in [1,10,60]},
             'largest_cycle_gap_ms':int(gaps.gap_ms.max()) if len(gaps) else 0,
             'coverage_bin_status_counts':flow.coverage_status.value_counts().to_dict(),
             'valid_target_15min_bins':int(flow.valid_target.sum()),
             'coverage_edge_censored_bin_count':int(flow.edge_censored_span_ms.gt(0).sum()),
             'target_validity_rule':'Predeclared: valid only when at least one raw occupied cycle exists, no observed adjacent-cycle gap >1000ms intersects bin, and no unbracketed START/END edge span intersects bin. Missing or partial bins retain raw proxy counts but nullable *_target_* columns are NA. This is conservative observability gating, not proof of complete arrival coverage.',
             'zero_bin_interpretation_counts':flow.zero_interpretation.value_counts().to_dict(),
             'june1_legacy_reproduction':june,
             'central_official_selection_polygon_lonlat':CENTRE.tolist(),
             'method':'All 8 files read in full; aggregate identical object_id across chunks/partitions, no stitching different IDs. Class = strict >50% majority of TRACKING row classes over entire read track. In-zone hits use all TRACKING coordinates; count each majority-vehicle ID once at earliest in-zone timestamp, only if timestamp in target week. Strict pair = latest out time greater than earliest in time and different arm; multi-in retained and flagged. Day25 provides midnight buffer. central/centre_proxy fields use the official track_selection_polygon.geojson, not a geometric intersection centre. Ray-cast boundary convention identical to previous audit. Distinct raw timestamps represent observable occupied processing cycles; no-object empty cycles cannot be detected; gap span is not certified sensor downtime. Rows outside target window inform full-track classification/endpoints only. This is an offline audit: full-track majority class and exit confirmation are known after trajectory completion, and publication already selects trajectories intersecting the selection polygon; first-in timestamp is not sufficient to make the label available online.'}
    (HERE/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    write_findings(audit,flow,v)
    print(json.dumps({k:v for k,v in audit.items() if k not in ['partitions','method']},ensure_ascii=False,indent=2),flush=True)


def selfcheck():
    square=np.array([[0,0],[1,0],[1,1],[0,1],[0,0]])
    assert contains(np.array([.5,2,-1]),np.array([.5,.5,.5]),square).tolist()==[True,False,False]
    # Two chunks of one id must reduce to exactly one trajectory and earliest hit.
    a=pd.DataFrame({'raw_first_ms':[START-100],'raw_last_ms':[START+1],'raw_points':[2],
                    'east_in_first_ms':[START+1],'east_in_last_ms':[START+1]},index=[7])
    b=pd.DataFrame({'raw_first_ms':[START+2],'raw_last_ms':[START+BIN],'raw_points':[2],
                    'east_in_first_ms':[START+2],'east_in_last_ms':[START+BIN]},index=[7])
    m=merge_stats([a,b])
    assert len(m)==1 and m.loc[7,'raw_points']==4 and m.loc[7,'east_in_first_ms']==START+1
    timestamps=np.array([START-1,START,START+BIN-1,START+BIN,END-1,END])
    included=(timestamps>=START)&(timestamps<END)
    assert included.tolist()==[False,True,True,True,True,False]
    assert ((timestamps[included]-START)//BIN).tolist()==[0,0,1,671]
    for z,p in ZONES.items():
        center=p[:-1].mean(axis=0)
        assert contains(np.array([center[0]]),np.array([center[1]]),p)[0],z
    print('selfcheck passed: polygons, cross-chunk unique-id once, half-open weekly/bin edges')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--process',nargs='+',type=Path)
    parser.add_argument('--finalize',action='store_true')
    parser.add_argument('--selfcheck',action='store_true')
    args=parser.parse_args()
    if args.selfcheck:selfcheck()
    if args.process:
        for path in args.process:process(path)
    if args.finalize:finalize()
