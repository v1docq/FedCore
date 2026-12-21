"""Independent post-run recount: NumPy/standard library, no FedCore or Torch.

Run only after the supervised GPU process has stopped. Reads a copied evidence
directory and the post-run remote file/ZIP inventory. Never evaluates a model.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def physical_bytes(genotype):
    """Independent CIFAR ResNet18 tensor count, including BN running buffers."""
    planes=(64,64,128,128,256,256,512,512)
    incoming=(64,64,64,128,128,256,256,512)
    paths=tuple(f'layer{stage}.{block}' for stage in range(1,5) for block in range(2))
    choices={gene['aliases'][0]:gene for gene in genotype['genes']}
    total=4*(64*3*9)+16*64+8+4*(512*10+10)
    for path,outer,ins in zip(paths,planes,incoming):
        gene=choices[path]
        width=gene['choice'].get('keep_channels',outer)
        rank=gene['choice'].get('rank')
        total+=4*width*ins*9+16*width+8
        total+=4*(outer*width*9 if rank is None else rank*width*9+outer*rank)
        total+=16*outer+8
        if ins!=outer:
            total+=4*outer*ins+16*outer+8
    return total


def dense_genotype():
    return {'schema_version':1,'profile':'cv_internal_channels_v1','genes':[
        {'aliases':[f'layer{stage}.{block}'],'recipe':'DenseCV','choice':{},'recovery':'none'}
        for stage in range(1,5) for block in range(2)]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('evidence',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    base=args.evidence.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    checks=[]
    def check(name,condition,details=None):
        checks.append({'check':name,'passed':bool(condition),'details':details})
    def read(relative,default=None):
        path=base/relative
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default
    worker_report=read('report.json')
    report=worker_report or {}
    protocol=read('protocol.json',{})
    supervision=read('pilot-2-supervision.json',{})
    receipt=read('launch-receipt-pilot-2-2026-10-22.json',{})
    guard=read('pilot-2-budget-guard.json',{})
    check('repeat_guard_terminal',guard.get('status') in ('finished','stopped'))
    check('repeat_budget_authorized',receipt.get('one_repeat_authorized') is True and receipt.get('automatic_retry') is False and receipt.get('repeat_slot_seconds')==13020)
    check('cumulative_budget',guard.get('total_charged_seconds',float('inf'))<=14400 and guard.get('prior_charged_seconds')==1379.477359779179 and guard.get('within_approved_total') is True)
    files=read('remote-file-inventory.json',{})
    filemap=files.get('files',{})
    ledger=[json.loads(line) for line in (base/'ledger.jsonl').read_text().splitlines() if line]
    heartbeats=[json.loads(line) for line in (base/'heartbeats.jsonl').read_text().splitlines() if line]
    source=read('source_manifest.json',{})
    if 'supplied' in source: source=source['supplied']
    if worker_report is None:
        # A SIGKILL prevents the worker's finally block. This derived record is
        # written under analysis/, never backfilled as a fabricated raw report.
        last_stage=next((row['stage'] for row in reversed(ledger) if row.get('event')=='stage_started'),'unknown')
        reason=guard.get('reason') if guard.get('reason')=='remaining_budget_deadline' else supervision.get('reason')
        report={'status':'supervisor_interrupted_'+last_stage,'stop_reason':reason,
            'failure':None,'protocol_sha256':supervision.get('protocol_sha256'),
            'wall_seconds':supervision.get('elapsed_seconds'),
            'peak_allocated_bytes':max((row.get('peak_allocated_bytes',0) for row in heartbeats),default=0),
            'peak_reserved_bytes':max((row.get('peak_reserved_bytes',0) for row in heartbeats),default=0)}
        report['all_short_attempts']={path.stem.removesuffix('_attempts'):json.loads(path.read_text()) for path in (base/'search').glob('*_attempts.json')}
        report['recovered']={path.stem:json.loads(path.read_text()) for path in (base/'recovery').glob('*.json')}
        report['absolute_deadline']=receipt['launch_monotonic']+13010
        check('supported_external_interruption',reason in ('external_gpu_contention','remaining_budget_deadline','deadline','telemetry_unavailable','memory'))
    check('protocol_digest',digest(protocol)==report.get('protocol_sha256')==receipt.get('protocol_sha256'))
    check('source_commit',source.get('source_commit')==receipt.get('source_commit')=='3bc0825a9ef1bcd0ac8eb0181b6d5314b57ebb8d')
    check('wheel_identity',source.get('wheel_sha256')==receipt.get('wheel_sha256'))
    check('terminal_observation',supervision.get('status') in ('finished','stopped') or guard.get('status')=='stopped')
    check('free_gpu_admission',supervision.get('preflight_gpu_processes')==[])
    elapsed=guard.get('elapsed_seconds',math.inf)
    prior=guard.get('prior_charged_seconds',math.inf)
    packet=read('launch-packet-pilot-2.json',{})
    check('independent_total_time',all(type(value) in (float,int) and math.isfinite(value) and value>=0 for value in (elapsed,prior))
          and elapsed<=13020 and math.isclose(guard.get('total_charged_seconds',math.inf),prior+elapsed,abs_tol=1e-8)
          and prior+elapsed<=14400)
    check('repeat_packet_identity',packet.get('launch_monotonic')==receipt.get('launch_monotonic') and packet.get('prior_charged_seconds')==prior
          and packet.get('repeat_slot_seconds')==receipt.get('repeat_slot_seconds')==13020
          and checksum(base/'launch-packet-pilot-2.json')==receipt.get('packet_sha256'))
    check('outer_guard_identity',checksum(base/'retry_budget_guard.py')==receipt.get('budget_guard_sha256')
          and receipt.get('parent_packet_sha256')=='2c4034abefd3a4301bda6191af8086018e71440b2d588546383f655bda6e98da')
    check('slot_limit',report.get('wall_seconds',math.inf)<=elapsed and supervision.get('elapsed_seconds',math.inf)<=elapsed)
    if worker_report:
        check('worker_clock_contained',receipt['launch_monotonic']<=report['started_at']<=report['ended_at']<=receipt['launch_monotonic']+elapsed)
    check('saved_pytorch_counters_within_limit',report.get('peak_allocated_bytes',math.inf)<=36*1024**3 and report.get('peak_reserved_bytes',math.inf)<=36*1024**3)
    check('rss_limit',supervision.get('peak_rss_bytes',math.inf)<=16*1024**3)
    check('no_remaining_owned_processes',not files.get('remaining_owned_pids',[]))
    roles=read('data_roles.json',{})
    if roles:
        sets=[set(roles[name]) for name in ('train','calibration','search_validation')]
        check('data_partition_sizes',[len(values) for values in sets]==[44000,1000,5000])
        check('training_partition_complete',set.union(*sets)==set(range(50000)) and sum(map(len,sets))==50000)
        if report.get('data',{}).get('roles_sha256'):
            check('data_roles_digest',digest(roles)==report['data']['roles_sha256'])
        check('split_seed',roles.get('seed')==protocol['split_seed'])
    epochs=[row for row in ledger if row.get('event')=='baseline_epoch']
    baseline=read('baseline.json',report.get('baseline'))
    if report.get('baseline') and report['baseline']['validation'] != baseline['validation']:
        raise ValueError('Baseline validation metrics and prediction_file must match report.json')
    if baseline:
        check('baseline_80_full_epochs',[row['epoch'] for row in epochs]==list(range(1,81)) and all(row['rows']==44000 for row in epochs))
        check('baseline_update_count',baseline['training']['updates']==80*math.ceil(44000/128))
        check('baseline_training_admission',baseline['validation']['top1']>=.9 and baseline['training']['all_parameters_received_finite_gradients'] and baseline['training']['all_parameter_tensors_changed'])
        check('baseline_physical_bytes',baseline['tensor_bytes']==physical_bytes(dense_genotype()))
    if worker_report is None:
        expected_partials=[f'partial/baseline_epoch_{epoch:03d}.pt' for epoch in range(20,len(epochs)+1,20)]
        check('partial_weight_snapshots',bool(expected_partials) and all(name in filemap for name in expected_partials))
        for name in expected_partials:
            check('partial_storage_payload:'+name,filemap.get(name,{}).get('torch_zip_storage_bytes')==physical_bytes(dense_genotype()))
        check('completed_epoch_integrity',[row['epoch'] for row in epochs]==list(range(1,len(epochs)+1))
              and all(row['rows']==44000 and row['updates']==row['epoch']*math.ceil(44000/128) for row in epochs))
    for relative,record in filemap.items():
        path=base/relative
        if path.is_file():
            check('copied_file:'+relative,path.stat().st_size==record['bytes'] and checksum(path)==record['sha256'])
    prediction_counts={'files':0,'rows':0}
    def predictions(record,namespace):
        relative=record.get('prediction_file')
        if not isinstance(relative,str) or not relative.strip():
            raise ValueError(f'Missing prediction_file for {namespace} quality recount')
        path=(base/relative).resolve()
        check('prediction_path:'+relative,path.is_relative_to(base) and path.is_file())
        if not path.is_relative_to(base) or not path.is_file(): return
        check('prediction_hash:'+relative,checksum(path)==record['prediction_sha256'])
        with np.load(path,allow_pickle=False) as data:
            rowids,labels,predicted,loss=[data[key] for key in ('row_ids','labels','predictions','cross_entropy')]
        expected=roles.get('search_validation',[]) if namespace=='validation' else list(range(10000))
        n=len(rowids)
        check('prediction_vector_shapes:'+relative,all(values.ndim==1 and len(values)==n for values in (rowids,labels,predicted,loss)) and n>0)
        correct=int(np.count_nonzero(labels==predicted))
        ce=math.fsum(float(value) for value in loss)/n
        check('prediction_rows:'+relative,rowids.tolist()==expected and n==record['rows'])
        check('prediction_values:'+relative,np.isfinite(loss).all() and np.all((labels>=0)&(labels<10)) and np.all((predicted>=0)&(predicted<10)))
        check('prediction_recount:'+relative,correct==record['correct'] and correct/n==record['top1'] and math.isclose(ce,record['cross_entropy'],rel_tol=1e-11,abs_tol=1e-11))
        prediction_counts['files']+=1
        prediction_counts['rows']+=n
    if baseline: predictions(baseline['validation'],'validation')
    attempts=report.get('all_short_attempts',{})
    genotypes={digest(dense_genotype()):dense_genotype()}
    attempt_rows=[]
    selected={}
    byte_ceiling=math.floor(.8*physical_bytes(dense_genotype()))
    for run,records in attempts.items():
        for record in records:
            key=record['solution_id']
            genotypes[key]=record['genotype']
            check('canonical_id:'+run+':'+key,digest(record['genotype'])==key)
            check('timely_completion:'+run+':'+key,not record['completed_within_deadline'] or record['ended_at']<=min(record['deadline'],report['absolute_deadline']))
            late_journal=any(event.get('event')=='short_deadline_excluded_after_journal' and event.get('run')==run
                             and event.get('solution_id')==key for event in ledger)
            check('journal_overrun_exclusion:'+run+':'+key,not late_journal or record['completed_within_deadline'] is False)
            if 'tensor_bytes' in record:
                check('physical_bytes:'+run+':'+key,physical_bytes(record['genotype'])==record['tensor_bytes'])
            if record['status']=='succeeded':
                checkpoint=record.get('checkpoint',{})
                proof=filemap.get(checkpoint.get('path'),{})
                check('short_artifact_identity:'+run+':'+key,checkpoint.get('phase')=='short' and checkpoint.get('solution_id')==key
                      and checkpoint.get('artifact_id')==digest({'solution_id':key,'checkpoint_sha256':checkpoint.get('sha256'),'phase':'short'}))
                check('short_physical_storage:'+run+':'+key,checkpoint.get('tensor_bytes')==record['tensor_bytes']==proof.get('torch_zip_storage_bytes'))
                check('short_file_integrity:'+run+':'+key,checkpoint.get('sha256')==proof.get('sha256')
                      and checkpoint.get('file_bytes')==proof.get('bytes')==record.get('checkpoint_file_bytes'))
                check('short_saved_reload_evidence:'+run+':'+key,checkpoint.get('gpu_reload_exact') is True and checkpoint.get('completed_within_deadline') is True)
            if record['status']=='succeeded' or any(record.get(field) is not None
                                                   for field in ('top1','cross_entropy','prediction_file')):
                predictions(record,'validation')
            attempt_rows.append({'run':run,'attempt_id':record['attempt_id'],'solution_id':key,'status':record['status'],
                'tensor_bytes':record.get('tensor_bytes'),'cost_ratio':record.get('cost_ratio'),
                'cross_entropy':record.get('cross_entropy'),'top1':record.get('top1'),
                'wall_seconds':record['wall_seconds'],'timely':record['completed_within_deadline'],
                'under_ceiling':record.get('tensor_bytes',math.inf)<=byte_ceiling})
        if run in ('random','evolution'):
            check('charged_evaluations:'+run,len(records)<=12 and len({row['solution_id'] for row in records})==len(records))
            candidates=[row for row in records if row['status']=='succeeded' and row['completed_within_deadline'] is True
                        and row.get('quality_accepted') is True and type(row.get('tensor_bytes')) is int
                        and 0<row['tensor_bytes']<=byte_ceiling and type(row.get('cross_entropy')) in (float,int)
                        and math.isfinite(row['cross_entropy']) and type(row.get('solution_id')) is str and bool(row['solution_id'])]
            candidates.sort(key=lambda row:(row['cross_entropy'],row['tensor_bytes'],row['solution_id']))
            selected[run]=candidates[0]['solution_id'] if candidates else None
    if 'random' in attempts and 'evolution' in attempts:
        prefix_random={row['solution_id']:row for row in attempts['random'][:4]}
        prefix_evolution={row['solution_id']:row for row in attempts['evolution'][:4]}
        check('independent_prefix4_membership',len(prefix_random)==len(prefix_evolution)==4 and set(prefix_random)==set(prefix_evolution))
        for identity in sorted(set(prefix_random)&set(prefix_evolution)):
            first,second=prefix_random[identity],prefix_evolution[identity]
            check('prefix_independent_metrics:'+identity,first['genotype']==second['genotype'] and first['prediction_file']!=second['prediction_file']
                  and all(first[field]==second[field] for field in ('tensor_bytes','cross_entropy','top1')))
    if report.get('finalist_solution_ids') is not None:
        check('finalist_recount',selected==report['finalist_solution_ids'])
        check('ceiling_recount',byte_ceiling==report['byte_ceiling'])
    derived_evolution=None
    for run in ('random','evolution'):
        result=read('search/'+run+'.json')
        if result:
            check('proposal_budget:'+run,result['created_proposals']<=48)
            check('evaluation_charge:'+run,result['charged_evaluations']==len(attempts.get(run,[])))
            if run=='evolution':
                check('actual_evolution_engine',result['engine']=='FedcoreEvoOptimizer' and result['strict_deadline'] is True)
                by_id={row['solution_id']:row for row in attempts.get(run,[])}
                for event in result['trace']:
                    if event['event']=='evaluated' and event['canonical_solution_id'] in by_id:
                        row=by_id[event['canonical_solution_id']]
                        check('common_deadline:'+row['solution_id'],not row['completed_within_deadline'] or event['completed_within_deadline'] is True)
        elif run=='evolution':
            events=[row['trace'] for row in ledger if row.get('event')=='evolution_trace']
            terminal=[event for event in events if event.get('event')=='stopped']
            if terminal:
                stop=terminal[-1]
                check('evolution_terminal_trace_budget',len(terminal)==1 and stop['charged_evaluations']==len(attempts.get(run,[]))
                      and stop['charged_evaluations']<=12 and stop['created_proposals']<=48 and stop['elapsed_seconds']<=1800)
                evaluated={event['canonical_solution_id']:event for event in events if event.get('event')=='evaluated'}
                for row in attempts.get(run,[]):
                    event=evaluated.get(row['solution_id'],{})
                    check('journalled_common_completion:'+row['solution_id'],row.get('common_search_completed_at')==event.get('ended_at')
                          and (not row['completed_within_deadline'] or event.get('completed_within_deadline') is True))
                derived_evolution={'evidence_source':'ledger.jsonl evolution_trace; not a replacement for missing search/evolution.json',
                    'terminal_trace':stop,'recorded_evaluations':len(attempts.get(run,[])),'original_search_report_present':False}
    recovered=report.get('recovered',{})
    tape=read('recovery_tape.json')
    if tape:
        rawtape=[(entry['row_ids'],entry['augmentation_seed']) for entry in tape['updates']]
        check('tape_digest',digest(rawtape)==tape['sha256'] and len(rawtape)==200 and all(len(ids)==128 for ids,_seed in rawtape))
        check('tape_train_only',all(set(ids)<=set(roles['train']) for ids,_seed in rawtape))
    artifacts={}
    if baseline: artifacts[baseline['artifact_id']]=baseline
    for solution,artifact in recovered.items():
        artifacts[artifact['artifact_id']]=artifact
        check('recovery_complete:'+solution,artifact['recovery_updates']==200 and tape and artifact['recovery_tape_sha256']==tape['sha256'])
        check('recovery_identity_and_phase:'+solution,artifact['solution_id']==solution and artifact['phase']=='recovered_200_updates' and artifact.get('completed_within_deadline') is True)
        check('recovery_physical:'+solution,solution in genotypes and physical_bytes(genotypes[solution])==artifact['tensor_bytes'])
        predictions(artifact['validation'],'validation')
    if recovered: check('recovery_cap',len(recovered)<=6)
    recovered_roles=[role for row in recovered.values() for role in row.get('roles',[])]
    check('recovery_roles_unique',len(set(recovered_roles))==len(recovered_roles))
    if report.get('status')=='completed':
        expected_roles={'dense_recovery','fixed_prune','fixed_svd','fixed_hybrid'}
        expected_roles.update(run+'_finalist' for run,key in selected.items() if key is not None)
        check('recovery_exact_roles',set(recovered_roles)==expected_roles)
        check('recovery_solution_keys',{row['solution_id'] for row in recovered.values()}==set(recovered))
    seal=read('frozen_selection.json')
    if seal:
        check('sealed_artifact_set',dict(seal['complete_recovery_sha256'])=={key:row['sha256'] for key,row in artifacts.items()})
        expected_roles=[['dense_original',baseline['artifact_id']]]+[[role,row['artifact_id']] for row in recovered.values() for role in row['roles']]
        check('seal_protocol_roles_solutions',seal['protocol_sha256']==receipt['protocol_sha256'] and sorted(seal['roles'])==sorted(expected_roles)
              and seal['solution_ids']=={key:row['solution_id'] for key,row in artifacts.items()} and seal['all_artifacts']==artifacts)
        admission=read('selected_artifacts_admission.json',{})
        admitted={key:{field:row[field] for field in ('path','sha256','file_bytes','phase','solution_id','tensor_bytes')} for key,row in artifacts.items()}
        check('seal_admission_consistent',admission.get('artifacts')==admitted and admission.get('artifact_count')==len(artifacts)
              and admission.get('admission_sha256')==digest(admitted) and admission.get('roles')==sorted(recovered_roles)
              and tape is not None and admission.get('recovery_tape_sha256')==tape['sha256'])
        if worker_report:check('worker_reports_test_after_seal',report.get('test_opened_after_frozen_selection') is True)
    for key,artifact in artifacts.items():
        check('artifact_identity:'+key,key==digest({'solution_id':artifact['solution_id'],'checkpoint_sha256':artifact['sha256'],'phase':artifact['phase']}))
        proof=filemap.get(artifact['path'],{})
        check('checkpoint_bytes:'+key,proof.get('sha256')==artifact['sha256'] and proof.get('bytes')==artifact['file_bytes'])
        check('checkpoint_physical_storage:'+key,proof.get('torch_zip_storage_bytes')==artifact['tensor_bytes'])
        check('checkpoint_gpu_reload:'+key,artifact.get('gpu_reload_exact') is True)
    official=report.get('official_test',{})
    if worker_report and report.get('status')=='completed':
        check('official_artifact_set',set(official)==set(artifacts))
    final_rows=[]
    dense_recovery=next((row for row in recovered.values() if 'dense_recovery' in row['roles']),None)
    threshold=None if dense_recovery is None or not official else official[dense_recovery['artifact_id']]['top1']-.02
    for key,metrics in official.items():
        predictions(metrics,'test')
        artifact=artifacts[key]
        acceptance={'storage_accepted':artifact['tensor_bytes']<=byte_ceiling,'quality_accepted':metrics['top1']>=threshold,
                    'accepted':artifact['tensor_bytes']<=byte_ceiling and metrics['top1']>=threshold}
        check('final_acceptance:'+key,acceptance==report['final_acceptance'][key])
        final_rows.append({'artifact_id':key,'solution_id':artifact['solution_id'],'roles':artifact.get('roles',['dense_original']),
            'tensor_bytes':artifact['tensor_bytes'],'ratio':artifact['tensor_bytes']/physical_bytes(dense_genotype()),
            'file_bytes':artifact['file_bytes'],'top1':metrics['top1'],'cross_entropy':metrics['cross_entropy'],
            'delta_pp_vs_dense_recovery':100*(metrics['top1']-(threshold+.02)),**acceptance})
    def latency_admission(record,label):
        passed=[]
        check('aa_batch_set:'+label,set(record.get('batches',{}))=={'1','128'})
        for batch,data in record.get('batches',{}).items():
            pairs=data['pairs']
            orders=[pair['order'] for pair in pairs]
            check('timing_pair_count:'+label+':'+batch,len(pairs)==20 and orders==['AB','BA']*10)
            for clock in ('cuda_event','synchronized_wall'):
                field=clock+'_seconds'
                ratios=[pair['B'][field]/pair['A'][field] for pair in pairs]
                check('timing_raw_ratio:'+label+':'+batch+':'+clock,
                    all(pair['A'][field]>0 and pair['B'][field]>0 and math.isfinite(ratio)
                        and math.isclose(ratio,pair[clock+'_ratio_B_over_A'],rel_tol=1e-12) for pair,ratio in zip(pairs,ratios)))
                median=statistics.median(ratios)
                inside=sum(.85<=value<=1.15 for value in ratios)
                order_ratio=statistics.median(ratios[::2])/statistics.median(ratios[1::2])
                accepted=.95<=median<=1.05 and inside>=18 and .90<=order_ratio<=1.10
                stored=data[clock+'_admission']
                check('aa_recount:'+label+':'+batch+':'+clock,accepted==stored['accepted']
                    and inside==stored['inside_15_percent'] and math.isclose(median,stored['median_ratio'],rel_tol=1e-12)
                    and math.isclose(order_ratio,stored['ab_ba_median_ratio'],rel_tol=1e-12))
                passed.append(accepted)
        result=bool(passed) and all(passed)
        check('aa_overall:'+label,result==record.get('accepted',False))
        return result
    initial=report.get('initial_aa',{})
    initial_pass=latency_admission(initial,'initial') if initial.get('batches') else False
    latency_rows=[]
    latency=report.get('latency',{})
    baseline_id=None if baseline is None else baseline['artifact_id']
    reference_pass=bool(latency.get(baseline_id,{}).get('AA',{}).get('accepted',False))
    for key,result in latency.items():
        if key=='incomplete': continue
        own_pass=latency_admission(result['AA'],'final:'+key)
        admitted=initial_pass and reference_pass and own_pass
        if 'comparison_admitted' not in result:
            check('incomplete_latency_excluded:'+key,'incomplete' in latency and 'AB' not in result)
            continue
        check('ab_admission:'+key,result['comparison_admitted']==admitted and ('AB' in result)==admitted)
        for batch,observation in result.get('AB',{}).get('batches',{}).items():
            pairs=observation['pairs']
            check('ab_pairs:'+key+':'+batch,len(pairs)==20 and [pair['order'] for pair in pairs]==['AB','BA']*10)
            for clock in ('cuda_event','synchronized_wall'):
                field=clock+'_seconds'
                ratios=[pair['B'][field]/pair['A'][field] for pair in pairs]
                check('ab_ratios:'+key+':'+batch+':'+clock,all(value>0 and math.isfinite(value)
                    and math.isclose(value,pair[clock+'_ratio_B_over_A'],rel_tol=1e-12) for pair,value in zip(pairs,ratios)))
                ratio=statistics.median(ratios)
                latency_rows.append({'artifact_id':key,'batch':int(batch),'clock':clock,'pairs':len(pairs),
                    'reference_ms':1000*statistics.median(pair['A'][field] for pair in pairs),
                    'candidate_ms':1000*statistics.median(pair['B'][field] for pair in pairs),
                    'median_paired_B_over_A':ratio,'observed_speedup':1/ratio,
                    'time_reduction_percent':100*(1-ratio),'min_pair_ratio':min(ratios),'max_pair_ratio':max(ratios)})
    summary={'schema':'fedcore-a100-independent-recount-v1','status':report.get('status'),
        'verification_consistent':all(item['passed'] for item in checks),'checks':len(checks),
        'worker_report_present':worker_report is not None,
        'peak_memory_scope':'worker final CUDA counters' if worker_report else 'largest saved cumulative heartbeat counters; not a final lifetime peak',
        'completed_epoch_updates':sum(row['updates']-(epochs[index-1]['updates'] if index else 0) for index,row in enumerate(epochs)),
        'last_observed_updates':max((row.get('updates',0) for row in heartbeats),default=0),
        'failed_checks':[item for item in checks if not item['passed']],
        'elapsed_seconds':report.get('wall_seconds'),'supervised_seconds':supervision.get('elapsed_seconds'),
        'repeat_guard':guard,'total_charged_seconds':guard.get('total_charged_seconds'),
        'epochs':epochs,'peak_allocated_bytes':report.get('peak_allocated_bytes'),
        'peak_reserved_bytes':report.get('peak_reserved_bytes'),'peak_rss_bytes':supervision.get('peak_rss_bytes'),
        'source_tensor_bytes':physical_bytes(dense_genotype()),'byte_ceiling':byte_ceiling,
        'attempt_counts':{run:dict(Counter(row['status'] for row in records)) for run,records in attempts.items()},
        'selected_finalists':selected,'selection_reported_by_worker':report.get('finalist_solution_ids') is not None,
        'prefix_order_matches':([row['solution_id'] for row in attempts.get('random',[])[:4]]==[row['solution_id'] for row in attempts.get('evolution',[])[:4]]),
        'derived_evolution_observation':derived_evolution,
        'prediction_recounts':prediction_counts,
        'final_rows':final_rows,'initial_aa':report.get('initial_aa'),'latency':report.get('latency',{}),
        'latency_rows':latency_rows,
        'stop_reason':report.get('stop_reason'),'failure':report.get('failure'),
        'limitations':['one configured model seed and one configured search seed; see recorded stages for actual completion','CE on search-validation is a search objective, not independent test',
                       'no statistical superiority or CUDA sparse-kernel claim']}
    outputs=[('analysis.json',summary),('checks.json',checks),('attempts.json',attempt_rows)]
    if derived_evolution is not None:outputs.append(('derived-evolution-observation.json',derived_evolution))
    if worker_report is None:outputs.append(('derived-interruption-outcome.json',report))
    for name,value in outputs:
        (args.output/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    if attempt_rows:
        with (args.output/'attempts.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=attempt_rows[0].keys());writer.writeheader();writer.writerows(attempt_rows)
    print(json.dumps({key:summary[key] for key in ('status','verification_consistent','checks','failed_checks','prediction_recounts','attempt_counts')}))
    return 0 if summary['verification_consistent'] else 1


if __name__=='__main__':
    raise SystemExit(main())
