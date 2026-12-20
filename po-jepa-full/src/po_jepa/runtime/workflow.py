"""交付工作流：复用原计算，只集中管理真实输入、运行阶段与回传结果。"""
from dataclasses import asdict, fields
import hashlib
import math
import os
import statistics
import json
from pathlib import Path
import platform
import sys
import traceback

import torch
import yaml
from . import cache, checks, comparison, data, environment, evaluation, resources, training

ROOT=Path(__file__).resolve().parents[3]


def read(path):
    """读取普通JSON；重复键及NaN/Inf拒绝，避免输入摘要含糊。"""
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('duplicate JSON key: '+key)
            result[key]=value
        return result
    def invalid(value):raise ValueError('nonfinite JSON value: '+value)
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=pairs,parse_constant=invalid)


def refuse_tubelet_test_variant(test_variant: str) -> None:
    """S25b：transfer 的 --test-variant 不能写 tubelet（写 dup、pair 都不行），测试集沿用训练数据集的。
    ENC21：encoder 同理（写 vjepa2、vjepa21 都不行），测试集的特征必须是训练数据集那个编码器编的。"""
    if any(item.split('=',1)[0].strip()=='tubelet' for item in test_variant.split(',')):
        raise ValueError('--test-variant 不能写 tubelet：测试集沿用训练数据集的 tubelet（两帧和单帧复制的特征不能跨着评测）')
    if any(item.split('=',1)[0].strip()=='encoder' for item in test_variant.split(',')):
        raise ValueError('--test-variant 不能写 encoder：测试集沿用训练数据集的编码器（V-JEPA 2 和 2.1 的特征不能跨着评测）')

def verify_bundle():
    """核本包源码/配置/公式清单，不依赖开发仓库或旧验收记录。"""
    manifest=read(ROOT/'MANIFEST.json')
    for name,digest in manifest['files_sha256'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or cache.file_sha(path)!=digest:
            raise ValueError('delivery source changed: '+name)
    cache.verify_fixed_protocol()
    return cache.file_sha(ROOT/'MANIFEST.json')


def model_identity(model):
    """实际参数和缓冲区摘要；相同种子不代替初态一致性。"""
    return {n:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(
        v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()) for n,v in model.state_dict().items()}


def preflight(features,output,device):
    """完整资源门槛：隔离试跑随机状态，成功后才能开始正式比较。"""
    with resources.isolated_randomness(device):
        return _preflight(features,output,device)


def _preflight(features,output,device):
    """核设备/缓存、五Phi三损失梯度、100正常更新与400窗验证成本。"""
    output.mkdir(parents=True,exist_ok=False)
    hardware=checks.device_metadata(device,output)
    assets=data.cache_identity(features);config=checks.load_protocol()   # CTX1-fix1：混合数据下逐个数据集核
    model,loss=comparison.build_condition('po_jepa_full',device)
    optimizer=comparison.make_optimizer(model)
    queries=data.diagnostic_queries()   # Codex STAGE1V3-fix6 P2：CTX32 起点区间 [32,56]，普通数据集仍是编号 0..3、起点 5
    batch=data.load_training_batch(features,queries,device=str(device))
    data.write_collections(batch,output/'source-collections')
    torch.cuda.reset_peak_memory_stats(device)
    diagnostic=checks.diagnostic_step(model,optimizer,batch,loss)
    torch.cuda.synchronize(device)
    memory=checks._memory(device)
    del model,optimizer,batch
    costs=resources.resource_check(features,output/'resources',device)
    report=dict(hardware=hardware,cache_identity=assets,diagnostic=diagnostic,gpu_memory=checks._memory(device),
        config_sha256=cache.file_sha(ROOT/'configs/train/default.yaml'),
        v4_overlay_sha256=cache.file_sha(ROOT/'configs/train/v4.yaml'),
        python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=cache.np.__version__,
        platform=platform.platform(),cpu_threads=torch.get_num_threads(),real_device_check_completed=True)
    report.update(gpu_memory=memory,resources=costs,resource_gate_completed=True)
    cache._write_json(output/'report.json',report)
    cache._write_json(output/'COMPLETE.json',dict(report_sha256=cache.file_sha(output/'report.json')))
    return report


def train_conditions(features,output,device,resume_from=None):
    """三条件各训练一次；实际2000×4共享查询，完整PO与消融的初始权重必须一致。"""
    output.mkdir(parents=True,exist_ok=False)
    registration,sequence,state=comparison.preregister()
    registration['delivery_manifest_sha256']=verify_bundle()
    runtime=environment.runtime_signature(device)
    if resume_from is not None:
        from .resume import verify_training_source
        verify_training_source(resume_from,registration,runtime)
    cache._write_json(output/'preregistration.json',registration)
    cache._write_json(output/'runtime.json',runtime)
    reports={};initial={}
    for condition in ('po_jepa_full','matched_transformer','po_jepa_no_consistency'):
        print('training '+condition,flush=True)
        model,loss=comparison.build_condition(condition,device)
        initial[condition]=model_identity(model)
        if condition=='po_jepa_no_consistency' and initial[condition]!=initial['po_jepa_full']:
            raise ValueError('full and no-consistency actual initial parameters differ')
        optimizer=comparison.make_optimizer(model)
        cache._write_json(output/f'initial-{condition}.json',initial[condition])
        source=Path(resume_from)/condition if resume_from is not None else None
        if source is not None and (source/'COMPLETE.json').exists():
            from .resume import copy_completed_condition
            comparison.verify_calibration_record(source,condition)   # prereg item 31(a): same calibration files as that training
            reports[condition]=copy_completed_condition(source,output/condition,registration,sequence,state)
            del model,optimizer
            continue
        reports[condition]=comparison.run_prepared_condition(condition,model,optimizer,
            sequence=sequence,generator_state=state,registration=registration,features=features,
            output=output/condition,device=device,loss_config=loss,
            validation_interval=checks.load_protocol()['validation']['interval_updates'],
            **({'resume_from':source} if source is not None and source.exists() else {}))
        del model,optimizer
    loss=comparison.loss_config_from_protocol(checks.load_protocol()['loss'])
    identity=comparison.identity_reference(features,output/'identity',device,loss,registration)
    table=comparison.comparison_table(reports,identity,registration)
    for condition in reports:   # prereg item 31(a): after the last calibration read, before the aggregate report
        comparison.verify_calibration_record(output/condition,condition)
    cache._write_json(output/'initial-models.json',initial)
    cache._write_json(output/'report.json',dict(conditions=reports,comparison=table,scientific_conclusions_verified=False))
    cache._write_json(output/'COMPLETE.json',dict(report_sha256=cache.file_sha(output/'report.json')))
    return reports


def verify_selection(root,report):
    """按生产FP64归约从400原值重建所有候选均值，然后核固定未来误差选点。"""
    # Stage 1 LC smoke 2026-12-20（vast，500 步跑完后报 validation metric/count differs）：以前这里写死 validation_ids × 起点
    # (0,5,10,15,20) × 时长，CTX32 / 混合数据的验证窗口（data.validation_queries）对不上，每个这样的 run 在训练后都失败。
    # 现在和 comparison.validate_condition 用同一个来源；普通数据集逐项和以前相同。
    expected=[asdict(q) for q in data.validation_queries()]
    budget=report['completed_updates'];interval=checks.load_protocol()['validation']['interval_updates']
    steps=list(range(0,budget+1,interval))
    if steps[-1]!=budget:steps.append(budget)
    if [r['step'] for r in report['validations']]!=steps:raise ValueError('validation schedule differs')
    for row in report['validations']:
        if row['windows']!=len(expected) or row['metric']!='future_jepa_distance':raise ValueError('validation metric/count differs')
        folder=root/'validations'/f"{row['step']:04d}";total=0.
        for offset in range(0,len(expected),4):
            batch=read(folder/f'{offset:04d}.json')
            if batch['queries']!=expected[offset:offset+4]:raise ValueError('validation query differs')
            values=torch.tensor(batch['values']['future_jepa_distance'],dtype=torch.float64)
            if values.shape!=(4,) or not torch.isfinite(values).all() or (values<0).any():raise ValueError('invalid validation values')
            total+=values.sum().item()
        if total/len(expected)!=row['mean']:raise ValueError('validation mean differs from original 400 values')
    best=min(report['validations'],key=lambda r:(r['mean'],r['step']))
    if best!=report['best']:raise ValueError('selected checkpoint differs from fixed future-only rule')
    return best


def load_training_run(root):
    """核自身完整训练产物，不以声明 PASS 或任意 checkpoint 代替实际完成证据。"""
    from .resume import verify_ledger
    root=Path(root).resolve()
    if (root/'FAILED.json').exists():raise ValueError('training run retains failure')
    if read(root/'COMPLETE.json')['report_sha256']!=cache.file_sha(root/'report.json'):raise ValueError('training report changed')
    registration=read(root/'preregistration.json')
    actual,sequence,state=comparison.preregister()
    actual['delivery_manifest_sha256']=verify_bundle()
    if registration!=actual:raise ValueError('training preregistration differs from current source/config')
    reports=read(root/'report.json')['conditions']
    if set(reports)!=set(comparison.CONDITIONS):raise ValueError('missing trained comparison condition')
    for condition,report in reports.items():
        folder=root/condition
        if ((folder/'FAILED.json').exists() or report['completed_updates']!=len(sequence)
            or report['query_sequence_sha256']!=registration['query_sequence_sha256']
            or read(folder/'COMPLETE.json')['report_sha256']!=cache.file_sha(folder/'report.json')
            or read(folder/'report.json')!=report or report['evidence_role']!='real_frozen_features'):
            raise ValueError('incomplete real condition: '+condition)
        verify_ledger(folder,sequence,state,registration,report['completed_updates'])
        verify_selection(folder,report)
    return reports


def runtime_comparison(training_root,device):
    """v4：评价时记录当前运行签名并与训练时的 runtime.json 逐项对照；只报告不阻断（换机评价是允许的）。"""
    current=environment.runtime_signature(device)
    source=Path(training_root)/'runtime.json'
    training_runtime=read(source) if source.exists() else None
    if training_runtime is None:
        return dict(current=current,training=None,matches=None,differences=['training runtime.json missing'])
    def flat(value,prefix=''):
        if isinstance(value,dict):
            return {k:v for key,item in value.items() for k,v in flat(item,prefix+key+'.').items()}
        return {prefix[:-1]:value}
    a,b=flat(training_runtime),flat(current)
    differences=sorted(k for k in a.keys()|b.keys() if a.get(k)!=b.get(k))
    return dict(current=current,training=training_runtime,matches=not differences,differences=differences)


def evaluate_conditions(features,training_root,output,device):
    """只读各条件的验证集选中点；不在test选点、不训练，identity也用显式目标设备。"""
    reports=load_training_run(training_root)
    output.mkdir(parents=True,exist_ok=False);records=[]
    runtime=runtime_comparison(Path(training_root),device)
    cache._write_json(output/'runtime.json',runtime)
    for condition in (*comparison.CONDITIONS,'identity'):
        print('evaluating '+condition,flush=True)
        model,loss=comparison.build_condition(condition,device);selected=None
        if condition!='identity':
            selected=reports[condition]['best'];optimizer=comparison.make_optimizer(model)
            evaluation.load_selected_checkpoint(condition,selected,model=model,optimizer=optimizer,
                config=loss,expected_provenance=selected['checkpoint_provenance'],root=Path(training_root)/condition)
            del optimizer
        evaluation.run_prepared_evaluation(model,condition,features,output/condition,loss,
            checkpoint_identity=selected,device=device)
        records.extend(read(p) for p in sorted((output/condition/'rows').glob('*.json')))
        del model
    comparisons=evaluation.paired_comparisons(records,evaluation.build_index())
    for condition in comparison.CONDITIONS:   # prereg item 31(a): after the last calibration read (pairing reads too), before the report
        comparison.verify_calibration_record(Path(training_root)/condition,condition)
    cache._write_json(output/'report.json',dict(paired_comparisons=comparisons,runtime_matches_training=runtime['matches'],
        runtime_differences=runtime['differences'],real_evaluation_run=True,scientific_conclusions_verified=False))
    cache._write_json(output/'COMPLETE.json',dict(report_sha256=cache.file_sha(output/'report.json')))


PLACEHOLDER='【待标定】'
CALIBRATED_MARK='calibrate 自动填入（v6'
SWEPT_MARK='sweep 选定'
OVERLAY=ROOT/'configs/train/v4.yaml'


def require_calibrated_weights(swept=False):
    """v7：改为核 configs/calibration/<系统>-<条数>-u<步数>.yaml（λ 与 σ_z 都已标定），不需要 sweep。

    v6：v6：v4.yaml 的 time_weight/space_weight 必须是 v6 calibrate 写入的值；占位值或 v5 旧标定都拒绝运行。

    swept=True（train/run/resume/evaluate）时还要求 sweep 已经按验证集选定 rho。
    """
    if checks.is_v7():
        path=checks.v7_calibration_path()
        if not path.exists() or checks.load_protocol().get('v7_uncalibrated'):
            raise ValueError(f'v7：{data.datasets.active().tag}（{checks.v7_updates()} 步）还没标定：请先运行 python run.py calibrate（会写入 {path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path}）')
        return
    lines=[l for l in OVERLAY.read_text(encoding='utf-8').splitlines() if l.strip().startswith(('time_weight:','space_weight:'))]
    if len(lines)!=2 or any(PLACEHOLDER in l or CALIBRATED_MARK not in l for l in lines):
        raise ValueError('一致性权重还没按 v6 方式标定：请先运行 python run.py calibrate（会自动写入 configs/train/v4.yaml）')
    if swept and any(SWEPT_MARK not in l for l in lines):
        raise ValueError('一致性权重还没有经过 sweep 选定：请先运行 python run.py sweep（会自动写入 configs/train/v4.yaml）')


def write_calibrated_weights(time_weight,space_weight,tag,rho=None):
    """把标定结果直接写进 v4.yaml 的 loss 段两行（sweep 时连同 calibration.rho 一行），免去手动改文件；其他行原样保留。"""
    text=OVERLAY.read_text(encoding='utf-8');out=[]
    values=[('time_weight',time_weight,f'{CALIBRATED_MARK}，{tag}）'),('space_weight',space_weight,f'{CALIBRATED_MARK}，{tag}）')]
    if rho is not None:values.append(('rho',rho,f'{SWEPT_MARK}（{tag}）；lambda_c = rho * median|grad L_JEPA| / median|grad L_c|'))
    for line in text.splitlines(keepends=True):
        stripped=line.lstrip()
        for key,value,comment in values:
            if stripped.startswith(key+':'):
                indent=line[:len(line)-len(stripped)]
                line=f"{indent}{key}: {value!r}    # {comment}\n"
        out.append(line)
    OVERLAY.write_text(''.join(out),encoding='utf-8')
    require_calibrated_weights(swept=rho is not None)


def write_v7_calibration(values,source):
    """v7：把 σ_z / λ 写进本数据集的标定文件（整份重写，保留已有键）。
    G14：一致性权重缩放下拒绝写（缩放后的 λ 会被当成同一变体的标定值写回去）。"""
    checks.require_variant_allowed(None,'calibrate（缩放后的 λ 会被当成同一变体的标定写回）')
    if data.datasets.active().base is not None:raise ValueError(f'{data.datasets.active().tag} 是扩训练集（DATA8K），沿用 {data.datasets.active().calibration_tag} 的标定，不另标定：先在 {data.datasets.active().calibration_tag} 上跑 calibrate')   # DATA8K：不能把 8000 条上量的值写进 2000 条的标定文件
    path=checks.v7_calibration_path();path.parent.mkdir(parents=True,exist_ok=True)
    current=yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {}
    # Prereg item 31(a)(iv): a finished calibration (λ written) may have been read by formal runs and is never rewritten;
    # only the calibrate run's own unfinished → finished transition writes here
    if (current or {}).get('time_weight') is not None:
        raise ValueError(f'{path.name} is a finished calibration and may have been read by formal runs (prereg item 31(a)(iv)); '
                         'it is not rewritten. Ask Jerry before recalibrating (move the old file aside as a record).')
    current={**dict(time_weight=None,space_weight=None,sigma_z=None),**current,**values}
    current['source']=source
    header=f'# v7 标定（run.py calibrate 自动写入，勿手改）：{data.datasets.active().tag}，{checks.v7_updates()} 步\n'
    path.write_text(header+yaml.safe_dump(current,allow_unicode=True,sort_keys=True),encoding='utf-8')
    checks.forget_calibration_read(path)   # prereg item 31(a): calibrate rewrites its own file between steps and reads it again
    return path


def _approved_train_caches(features):
    """TT5-fix1 的整套缓存核验。P2：混合数据（系统级训练）下逐个数据集在 scoped 里核 <root>/<tag>，返回 {tag: 核验结果}；
    没开混合数据时和以前一样返回一份。"""
    mixture=data.datasets.mixture()
    if mixture is None:
        return data.approved_cache_metadata(Path(features),splits=('train',))
    out={}
    for spec in mixture.components:
        with data.datasets.scoped(spec):
            out[spec.tag]=data.approved_cache_metadata(data.features_root(Path(features),spec),splits=('train',))
    return out


def calibrate_sigma_z(features,config,approved=None):
    """v7：在本数据集训练段的真实特征上标定建图带宽 σ_z（与 v4 real_feature_probe 相同规则）。

    W_ij 的特征项是 exp(-|Q Z_i - Q Z_j|^2/σ_z^2)，Q 是固定随机正交 16×1408（种子 1703）。
    取训练段内等距 8 条轨迹 × 帧 0/10/20，σ_z = sqrt(所有帧内 token 两两平方距离的中位数)。
    不同系统画面差别很大，沿用双势阱的 12.46 会让建图失去意义，所以每个系统各标一次。
    """
    cal=config['calibration'];mixture=data.datasets.mixture()
    # CTX 混合数据：每个数据集等距取 max(1, sigma_z_ids // 数据集数) 条，合在一起取一个中位数（混合数据只标定一次）
    specs=mixture.components if mixture is not None else (data.datasets.active(),)
    count=max(1,cal['sigma_z_ids']//len(specs)) if mixture is not None else cal['sigma_z_ids']
    rows=[(spec,spec.train_id(int(i*spec.train/count))) for spec in specs for i in range(count)]   # DATA8K：普通数据集 train_id 是恒等
    g=torch.Generator().manual_seed(config['model']['graph']['q_seed'])
    u,r=torch.linalg.qr(torch.randn(1408,config['model']['graph']['q_dim'],generator=g,dtype=torch.float64))
    q=(u*torch.where(r.diagonal()<0,-1.,1.)).T
    off=~torch.eye(256,dtype=torch.bool);pairs=[]
    # CTX32：登记上下文数据集的窗口都从 tick 32 起，σ_z 取同样平移后的帧（32、42、52）；其余数据集 shift = 0，和以前相同
    # P2：混合数据里全是登记上下文数据集（系统级训练）时同样平移 32；混着有和没有的混合数据不收
    registered=[data.datasets.registered_context(spec) for spec in specs]
    if any(registered) and not all(registered):
        raise ValueError('混合数据里一部分是登记上下文数据集、一部分不是：σ_z 的帧位置不统一，不标定')
    shift=data.datasets.REGISTERED_CONTEXT_TICKS if all(registered) else 0
    for spec,tid in rows:
        for tick in cal['sigma_z_ticks']:
            if mixture is None and data.datasets.registered_context():
                w=data.context_cache.read_window(Path(features)/f'{tid:04d}',start_tick=tick+shift,
                                                 duration_cycles=1.,expected_split='train',device='cpu')
            elif mixture is None:   # 关时和以前逐字相同
                w=data.cache.read_window(Path(features)/f'{tid:04d}',start_tick=tick,duration_cycles=1.,expected_split='train',device='cpu')
            elif shift:
                with data.datasets.scoped(spec):
                    w=data.context_cache.read_window(data.features_root(Path(features),spec)/f'{tid:04d}',start_tick=tick+shift,
                                                     duration_cycles=1.,expected_split='train',device='cpu')
            else:
                with data.datasets.scoped(spec):
                    w=data.cache.read_window(data.features_root(Path(features),spec)/f'{tid:04d}',start_tick=tick,
                                             duration_cycles=1.,expected_split='train',device='cpu')
            ok=approved if mixture is None or approved is None else approved[spec.tag]   # P2：混合数据按数据集核
            if ok is not None and w.provenance['actual_manifest_sha256']!=ok['manifest_sha256_by_id'][tid]:
                raise ValueError(f'轨迹 {tid} 的 manifest 和已核的整套缓存不一致：σ_z 不标定')
            z=w.inputs.raw_z[0].double()@q.T
            pairs.append((z[:,None]-z[None]).square().sum(-1)[off])
    pairs=torch.cat(pairs)
    ids=[tid for _,tid in rows] if mixture is None else [f'{spec.tag}/{tid}' for spec,tid in rows]
    return dict(sigma_z=float(pairs.median().sqrt()),sigma_z_ids=ids,sigma_z_ticks=[tick+shift for tick in cal['sigma_z_ticks']],
                featsq_quantiles_5_50_95=[float(pairs.quantile(x)) for x in (.05,.5,.95)])


def sweep_rho(features,output,device):
    """v6 消融：种子 1703 上，按 calibration.rho_grid 的每个 rho 各完整训练一次 full（2000 步、同一验证计划），
    按验证集最佳 future_jepa_distance 选 rho（不看测试集），把 rho 与对应 λ 写进 v4.yaml。

    λ 与 rho 成正比：λ(rho) = λ_标定 · rho / rho_标定，梯度中位数只在 calibrate 量一次。
    某个 rho 在第 early_check_updates 步被判为一致性太弱时停止该候选，不参与选择；其余候选照常跑。
    """
    if checks.is_v7():
        raise ValueError('v7 不做 sweep：rho 固定为 1.0（v6 sweep 显示 rho 对验证误差没有可测影响），只需 calibrate')
    output.mkdir(parents=True,exist_ok=False)
    config=checks.load_protocol();cal=config['calibration']
    if checks.model_seed()!=config['training']['initial_model_seed'] or checks.model_seed()!=1703:
        raise ValueError('sweep 只在种子 1703 上做')
    base=config['loss'];rho0=cal['rho']
    registration,sequence,state=comparison.preregister()
    registration['delivery_manifest_sha256']=verify_bundle()
    cache._write_json(output/'preregistration.json',registration)
    rows=[]
    for rho in cal['rho_grid']:
        weights=dict(time_weight=base['time_weight']*rho/rho0,space_weight=base['space_weight']*rho/rho0)
        print(f'sweep rho={rho} λ_t={weights["time_weight"]:.4g} λ_s={weights["space_weight"]:.4g}',flush=True)
        model,loss=comparison.build_condition('po_jepa_full',device)
        loss=comparison.replace(loss,**weights)
        row=dict(rho=rho,**weights,output=f'rho-{rho}')
        try:
            report=comparison.run_prepared_condition('po_jepa_full',model,comparison.make_optimizer(model),
                sequence=sequence,generator_state=state,registration=registration,features=features,
                output=output/row['output'],device=device,loss_config=loss,
                validation_interval=config['validation']['interval_updates'],target_rho=rho)
            row.update(status='completed',best_validation=report['best']['mean'],best_step=report['best']['step'],
                       consistency_monitor=report['consistency_monitor'])
        except comparison.ConsistencyTooWeak as error:
            row.update(status='consistency_too_weak',error=str(error))
        rows.append(row);del model
        cache._write_json(output/f"{row['output']}-result.json",row)
    eligible=[r for r in rows if r['status']=='completed' and r['consistency_monitor']['active']]
    if not eligible:
        cache._write_json(output/'sweep.json',dict(rows=rows,selected=None))
        raise ValueError('sweep 中所有 rho 的一致性都太弱或没跑完，停下把结果传回给 Jerry')
    best=min(eligible,key=lambda r:(r['best_validation'],r['rho']))
    result=dict(rows=rows,selected=best['rho'],rule='最小验证集 future_jepa_distance；并列取较小 rho；一致性太弱的候选不参与',
                v4_overlay_sha256_before=cache.file_sha(OVERLAY))
    write_calibrated_weights(best['time_weight'],best['space_weight'],f'JEPA 预训练后标定，sweep 选定 rho={best["rho"]}；{output.name}',rho=best['rho'])
    result['v4_overlay_sha256_after']=cache.file_sha(OVERLAY)
    cache._write_json(output/'sweep.json',result)
    for r in rows:
        print(f"rho={r['rho']}: {r['status']}"+(f"，验证集最佳 {r['best_validation']:.5f}（第 {r['best_step']} 步）" if r['status']=='completed' else ''),flush=True)
    print(f"已选定 rho={best['rho']} 并写入 configs/train/v4.yaml，可以开始三个种子的正式实验。",flush=True)
    return result


def _gradient_rows(model,sequence,features,device,loss,first_step):
    """逐 batch 求 JEPA/时间/空间三项各自的梯度范数，不更新参数。S28b：first_step 是 sequence[0] 在查询序列里的序号，
    多段切分按这个序号抽 k（和正式训练第同一步抽到的 k 相同）。"""
    return [training.consistency_gradient_norms(model,data.load_training_batch(features,q,device=str(device)),loss_config=loss,
                                                step=first_step+i)
            for i,q in enumerate(sequence)]


def calibrate_weights(features,output,device,delivery_manifest_sha256=None):
    """Prereg item 31(a)(iv): under v7 one calibrate at a time per calibration file (an exclusive lock file next to it, so two
    calibrate runs cannot both pass the finished-file check); the work is in _calibrate_weights."""
    if not checks.is_v7():
        return _calibrate_weights(features,output,device,delivery_manifest_sha256)
    path=checks.v7_calibration_path();path.parent.mkdir(parents=True,exist_ok=True)
    lock=path.with_name(path.name+'.calibrating')
    try:
        os.close(os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY))
    except FileExistsError:
        raise ValueError(f'{lock.name} exists: another calibrate is writing {path.name} (or one was interrupted; '
                         'remove the lock file only after checking no calibrate is running)') from None
    try:
        return _calibrate_weights(features,output,device,delivery_manifest_sha256)
    finally:
        lock.unlink()


def _calibrate_weights(features,output,device,delivery_manifest_sha256=None):
    """v6 λ 标定：lambda_c=rho*median|grad L_JEPA|/median|grad L_c|，在“只用 JEPA 训练 pretrain_updates 步之后”的模型上量。

    v5 在初始化状态下量：那时 P_out 读出很大、一致性损失是训练后的上千倍，梯度比 JEPA 大 100–800 倍，
    λ 被压到 1e-4 量级，正式训练中加权一致性只占总损失约 1e-6，full 与无一致性实际是同一个模型。
    这里先用与正式训练完全相同的初始化、查询序列、学习率调度和裁剪，只用 JEPA（λ=0，即无一致性条件）
    训练 pretrain_updates 步，越过初始化瞬态后，再在紧接着的 batches 个训练 batch 上量梯度。
    初始化状态的数值也一并记录，便于对照。不写 checkpoint；结果写 calibration.json 并自动写入 v4.yaml。
    """
    if data.datasets.active().base is not None:raise ValueError(f'{data.datasets.active().tag} 是扩训练集（DATA8K），沿用 {data.datasets.active().calibration_tag} 的标定，不另标定：先在 {data.datasets.active().calibration_tag} 上跑 calibrate')   # DATA8K
    if checks.is_v7():   # S26a-fix1：不覆写导入的 v7 标定（覆写后本目录的 v7 补跑会用上重算的值）
        path=checks.v7_calibration_path();record=path.parent/checks.IMPORT_RECORD
        if path.exists() and record.exists() and path.name in read(record).get('files',{}):
            raise ValueError(f'{path.name} 是从 v7 导入的（{checks.IMPORT_RECORD} 有记录）：本目录不能重新 calibrate 覆写它；'
                             'v8 的标定请在另一份工作树里跑')
        # Prereg item 31(a)(iv): a finished calibration may already have been read by formal runs, so calibrate does not rewrite it
        # (same rule as calibrate-addon). A file left half-written by an interrupted calibrate (λ still None) may be redone.
        if path.exists() and yaml.safe_load(path.read_text(encoding='utf-8')).get('time_weight') is not None:
            raise ValueError(f'{path.name} is a finished calibration and may have been read by formal runs (prereg item 31(a)(iv)); '
                             'calibrate does not rewrite it. Ask Jerry before recalibrating (move the old file aside as a record).')
    # TT5-fix1（Codex TT5 P1）：σ_z 直接读窗口，先核整套缓存（沙盒还核生成器版本），再逐窗口核 manifest，旧缓存不能写进标定
    approved=_approved_train_caches(features) if checks.is_v7() else None
    output.mkdir(parents=True,exist_ok=False)
    if checks.is_v7():
        sigma=calibrate_sigma_z(features,checks.load_protocol(),approved=approved)
        print(f"v7 σ_z 标定：{sigma['sigma_z']:.4f}（{data.datasets.active().tag}）",flush=True)
        write_v7_calibration(dict(sigma_z=sigma['sigma_z'],time_weight=None,space_weight=None),f'σ_z 已标定，λ 标定中；{output.name}')
        cache._write_json(output/'sigma_z.json',sigma)
    config=checks.load_protocol();cal=config['calibration']
    pre,count=cal['pretrain_updates'],cal['batches']
    sequence,_=comparison.learning.make_query_sequence(config)
    if pre+count>len(sequence):raise ValueError('pretrain_updates+batches exceeds the training sequence')
    model,loss=comparison.build_condition('po_jepa_no_consistency',device)
    model.train()
    initial=_gradient_rows(model,sequence[:count],features,device,loss,0)
    optimizer=comparison.make_optimizer(model);history=[]
    for step in range(pre):
        batch=data.load_training_batch(features,sequence[step],device=str(device))
        result=training.train_step(model,optimizer,batch,loss_config=loss,completed_steps=step,condition='no_consistency')
        history.append(dict(step=result.completed_steps,grad_norm_before_clip=result.grad_norm,**result.loss_values))
        if result.completed_steps%50==0:print(f'calibrate pretrain {result.completed_steps}/{pre} jepa={result.loss_values["jepa"]:.4f}',flush=True)
    rows=_gradient_rows(model,sequence[pre:pre+count],features,device,loss,pre)
    def summary(items):
        return dict(median={k:statistics.median(r[k] for r in items) for k in items[0]},
                    mean={k:sum(r[k] for r in items)/len(items) for k in items[0]})
    after,before=summary(rows),summary(initial)
    median=after['median'];rho=cal['rho']
    # LF：整体流结构的时间一致性由结构保证，时间支路不算（grad_time 记 0），只标 λ_s，λ_t 记 0
    structural=getattr(loss,'time_consistency','loss')=='structure'
    for key in (('grad_space',) if structural else ('grad_time','grad_space')):
        if not median[key]>0:raise ValueError(f'median {key} = {median[key]!r}；λ 的分母为 0，不能标定（不除出 inf）')
    def initial_weight(key):
        # S28b：P_out 零初始化时起点 Φ_τ = Id，一致性梯度恰为 0，初始状态这一组（只记录）记 None，不除出 inf
        if structural and key=='grad_time':return 0.
        return rho*before['median']['grad_jepa']/before['median'][key] if before['median'][key]>0 else None
    result=dict(rho=rho,batches=len(rows),statistic='median',method='v6_after_jepa_pretraining',
        pretrain_updates=pre,pretrain_history=history,per_batch=rows,median=median,mean=after['mean'],
        initial_state=dict(per_batch=initial,**before,
            time_weight=initial_weight('grad_time'),space_weight=initial_weight('grad_space')),
        time_weight=0. if structural else rho*median['grad_jepa']/median['grad_time'],space_weight=rho*median['grad_jepa']/median['grad_space'],
        **({'time_consistency':'structure'} if structural else {}),   # LF：只在整体流结构下记，默认时 calibration.json 逐键不变
        graph=dict(sigma_x=config['model']['graph']['sigma_x'],sigma_z=config['model']['graph']['sigma_z'],
                   max_modes=config['model']['graph']['max_modes']),
        v4_overlay_sha256_before=cache.file_sha(OVERLAY),
        note='time_weight/space_weight 已自动写入 configs/train/v4.yaml；三个种子共用这一组 λ')
    for key in (('space_weight',) if structural else ('time_weight','space_weight')):
        if not math.isfinite(result[key]):raise ValueError('calibrated weight is nonfinite: '+key)
        if not result[key]>0:raise ValueError('calibrated weight must be positive: '+key)
    # Prereg item 31(a)(iii): the calibration run records its code identity (same MANIFEST hash formal runs record),
    # checked unchanged before the calibration is written
    if delivery_manifest_sha256 is not None:
        if verify_bundle()!=delivery_manifest_sha256:raise ValueError('source bundle changed during calibrate')
        result['delivery_manifest_sha256']=delivery_manifest_sha256
    if checks.is_v7():
        path=write_v7_calibration(dict(time_weight=result['time_weight'],space_weight=result['space_weight'],rho=rho),
                                  f'JEPA 预训练 {pre} 步后标定；{output.name}')
        result['v7_calibration_file']=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        result['note']=f'σ_z 与 λ 已写入 {result["v7_calibration_file"]}；三个种子共用'
        result['v7_calibration_sha256']=cache.file_sha(path)   # prereg item 31(a)(iii): ties this run to the bytes formal runs record
    else:
        write_calibrated_weights(result['time_weight'],result['space_weight'],f'JEPA 预训练 {pre} 步后；{output.name}')
    result['v4_overlay_sha256_after']=cache.file_sha(OVERLAY)
    cache._write_json(output/'calibration.json',result)
    if delivery_manifest_sha256 is not None:
        # Prereg item 31(a)(iii): the Stage 1 judge identifies the calibration-producing run by (file, sha256) and its code identity
        complete=dict(command='calibrate',manifest_sha256=delivery_manifest_sha256,report_sha256=cache.file_sha(output/'calibration.json'))
        if 'v7_calibration_file' in result:
            complete.update(calibration_file=result['v7_calibration_file'],calibration_file_sha256=result['v7_calibration_sha256'])
        cache._write_json(output/'COMPLETE.json',complete)
    print(json.dumps(dict(time_weight=result['time_weight'],space_weight=result['space_weight'],median=median,
        initial_state_weights=dict(time=result['initial_state']['time_weight'],space=result['initial_state']['space_weight'])),
        ensure_ascii=False,indent=1))
    print('已写入 '+(result.get('v7_calibration_file') or 'configs/train/v4.yaml')+'，可以直接进行下一步 check。',flush=True)
    return result


def execute(args):
    """统一真实入口：检查失败即停止，保留退出证据；本地CPU测试不走此生产入口。"""
    if args.command=='calibrate':
        return calibrate_weights(Path(args.features_root),Path(args.output).resolve(),torch.device(args.device),delivery_manifest_sha256=verify_bundle()) and 0
    if checks.is_v7() and args.command in ('check','sweep'):
        # CNORM1 Codex P2：λ 取另一档时 check、sweep 不收（原来只在 run.py 外层拦）；均衡分母照常放行
        checks.require_consistency_switches_allowed(None,args.command)
    bundle_sha=verify_bundle();device=torch.device(args.device)
    if device.type!='cuda' or device.index is None:raise ValueError('explicit cuda:N target required')
    output=Path(args.output).resolve()
    if args.command=='resume' and output.is_relative_to(Path(args.resume_from).resolve()):
        raise ValueError('resume output must be outside the old training directory')
    output.mkdir(parents=True,exist_ok=False)
    stage='environment'
    try:
        cache._write_json(output/'environment.json',environment.verify_versions())
        stage='calibration'
        require_calibrated_weights(swept=args.command not in ('check','sweep'))
        if getattr(args,'condition',None) in ('transformer_consistency','fixed_fourier','po_jepa_rollout_sup'):   # 07 §2.6、08 §6：还要补跑标定（16 §3.2；和 addon.calibration.CALIBRATED_CONDITIONS 相同，测试核对）
            from .addon import calibration as addon_calibration
            addon_calibration.require_addon_calibration()
        if checks.is_v7() and args.command=='transfer':
            from . import v7jobs
            if not getattr(args,'condition',None) or not getattr(args,'test_variant',None):
                raise ValueError('transfer 需要 --condition 和 --test-variant')
            # S25b（Codex 审核 F1）：测试集沿用训练数据集的 tubelet。transfer_job 把 --test-variant 并到训练调节项上、同名以测试为准，
            # 写 tubelet=… 就能让两帧特征上训练的模型读单帧复制的测试缓存（或反过来）。v7jobs.py 在训练的源码身份里，所以拦在这里。
            refuse_tubelet_test_variant(args.test_variant)
            stage='transfer'
            report=v7jobs.transfer_job(Path(args.features_root),output/'job',device,args.condition,
                training_run=args.training_run,test_variant=args.test_variant)
            if verify_bundle()!=bundle_sha:raise ValueError('source bundle changed during run')
            cache._write_json(output/'COMPLETE.json',dict(command=args.command,condition=args.condition,
                manifest_sha256=bundle_sha,real_device=report['preflight']['hardware'],scientific_conclusions_verified=False))
            return 0
        if checks.is_v7() and args.command=='equal-step':
            from . import v7jobs
            stage='equal-step'
            report=v7jobs.equal_step_job(Path(args.features_root),output/'job',device,args.condition,
                training_run=args.training_run,limit_run=args.limit_run)
            if verify_bundle()!=bundle_sha:raise ValueError('source bundle changed during run')
            cache._write_json(output/'COMPLETE.json',dict(command=args.command,condition=args.condition,
                manifest_sha256=bundle_sha,real_device=report['preflight']['hardware'],scientific_conclusions_verified=False))
            return 0
        if checks.is_v7() and args.command in ('train','run','resume','evaluate'):
            # v7：每个任务只跑一个条件，互不依赖，可在排队的算力上并行提交；完整 check 单独做一次
            from . import v7jobs
            if args.command=='train':raise ValueError('v7 用 run --condition <条件>，不再一次训练全部条件')
            if not getattr(args,'condition',None):raise ValueError('v7 的 run/resume/evaluate 需要 --condition')
            stage='job'
            report=v7jobs.run_job(Path(args.features_root),output/'job',device,args.condition,
                resume_from=getattr(args,'resume_from',None),
                training_run=args.training_run if args.command=='evaluate' else None)
            if verify_bundle()!=bundle_sha:raise ValueError('source bundle changed during run')
            cache._write_json(output/'COMPLETE.json',dict(command=args.command,condition=args.condition,
                manifest_sha256=bundle_sha,real_device=report['preflight']['hardware'],scientific_conclusions_verified=False))
            return 0
        stage='preflight'
        receipt=preflight(Path(args.features_root),output/'check',device)
        if args.command=='sweep':
            stage='sweep'
            sweep_rho(Path(args.features_root),output/'sweep',device)
        if args.command in ('train','run','resume'):
            stage='training'
            if args.command=='resume':
                train_conditions(Path(args.features_root),output/'training',device,resume_from=args.resume_from)
            else: train_conditions(Path(args.features_root),output/'training',device)
        if args.command in ('evaluate','run'):
            stage='evaluation'
            train_root=output/'training' if args.command=='run' else Path(args.training_run)
            evaluate_conditions(Path(args.features_root),train_root,output/'evaluation',device)
        if verify_bundle()!=bundle_sha:raise ValueError('source bundle changed during run')
        cache._write_json(output/'COMPLETE.json',dict(command=args.command,manifest_sha256=bundle_sha,
            real_device=receipt['hardware'],scientific_conclusions_verified=False))
        return 0
    except Exception as error:
        cache._write_json(output/'FAILED.json',dict(stage=stage,error_type=type(error).__name__,
            message=str(error),traceback=traceback.format_exc(),automatic_retry=False))
        raise
