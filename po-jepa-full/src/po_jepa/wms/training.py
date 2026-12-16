"""WMS-b：标定、训练、选检查点和规划加载（docs/segments/WMS.md §8）。

目录（<R> 是 --run-root；<tag> = arms.variant_tag，例如 u10000-s1m-lf-sinvnyq）：
  <R>/<env>/<编码器>/<tag>/calibration/{calibration.json, COMPLETE.json}
  <R>/<env>/<编码器>/<tag>/train/<臂>/seed<种子>/
      registration.json   登记（作业、开关环境、协议 SHA、标定、特征清单 SHA、选择集窗口 SHA、来源 SHA、初始权重哈希…）
      checkpoints/step-<6 位>.pt   每个验证点一份（模型、优化器、到这一步为止的全部验证记录）
      checkpoints/resume.pt        收到 SIGTERM/SIGUSR1 或到时长上限时存的续跑点
      train-log.jsonl     每 100 步一行；selection.json、report.json、COMPLETE.json
退出码：0 完成；2 登记对不上（含标定不是在当前数据、编码器、源码、协议上标的，完成的任务的文件链对不上）；
        75 存了续跑点后退出（再跑同一命令接着跑）。已完成的任务再跑同一命令也重算登记、核 COMPLETE → selection → 检查点。

标定（和仿真 runtime.workflow.calibrate_weights 同一规则，种子 1703）：
  σ_z = sqrt(Q·Z 的帧内 token 两两平方距离的中位数)，Q 是固定随机正交 16×1408（种子 q_seed），在训练集按划分顺序等距 8 条
  （sigma_z_ids）、每条相位 0 的第 0、⌊K/3⌋、⌊2K/3⌋ 行（仿真是 33 帧里的 0、10、20）上量；
  λ_s = ρ·median|∇L_JEPA| / median|∇L_space|：po_jepa_no_consistency 按训练的同一批（种子 1703 的第 0… 步）只用 JEPA 训
  pretrain_updates 步，再在紧接着的 batches 个批上量；整体流结构 λ_t = 0。
训练：每步一批（A1、A3 是 TrainingBatch，A6 是 4 行片段），只由（种子，步号）决定，所以续跑和不中断逐位相同（CPU）。
  每 interval_updates 步（含第 0 步）在冻结的选择集窗口上验证：future_jepa_distance = losses.jepa_distance（双侧 LN 的 MAE）
  的均值，三臂同一指标、同一窗口；选点和早停用 comparison.best_validation / early_stop_decision（和仿真同一规则）。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import signal
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from po_jepa.losses import jepa_distance
from po_jepa.runtime import cache, comparison, training as rt
from po_jepa.wms import arms
from po_jepa.wms import batches as bt
from po_jepa.wms import encode as we
from po_jepa.wms import envs as ev
from po_jepa.wms import windows as wn

CALIBRATION_SCHEMA = "wms_calibration_v1"
REGISTRATION_SCHEMA = "wms_train_registration_v1"
CHECKPOINT_SCHEMA = "wms_train_checkpoint_v1"
SELECTION_SCHEMA = "wms_train_selection_v1"
EXIT_DONE, EXIT_REGISTRATION, EXIT_REQUEUE = 0, 2, 75
CALIBRATION_SEED = 1703
LOG_EVERY = 100
EVAL_CHUNK = 50


class RegistrationMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class Job:
    env: str
    encoder: str
    scale: str
    updates: int
    seed: int
    arm: str
    action_mechanism: str = "off"

    def __post_init__(self):
        ev.get(self.env)
        if self.encoder not in (*we.ENCODERS, we.FAKE):
            raise ValueError(f"encoder must be one of {(*we.ENCODERS, we.FAKE)}")
        arms.variant_tag(self.scale, self.updates)
        arms._check_choice(self.seed, arms.SEEDS, "seed")
        arms._check_choice(self.arm, arms.ARMS, "arm")
        arms._check_choice(self.action_mechanism, arms.ACTION_MECHANISMS, "action_mechanism")


@dataclass(frozen=True)
class Schedule:
    """训练日程（schedule_from_protocol 从协议读；测试可以直接构造小的）。"""
    updates: int
    microbatch: int
    interval: int
    early_stopping: dict | None
    durations: tuple[int, ...]


def schedule_from_protocol(cfg: dict) -> Schedule:
    value = cfg.get("early_stopping")
    return Schedule(int(cfg["training"]["updates_per_condition"]), int(cfg["training"]["microbatch"]),
                    int(cfg["validation"]["interval_updates"]), None if value is None else dict(value),
                    wn.durations_from_protocol(cfg))


def variant_root(run_root: Path, env: str, encoder: str, scale: str, updates: int) -> Path:
    return Path(run_root)/env/encoder/arms.variant_tag(scale, updates)


def job_dir(run_root: Path, job: Job) -> Path:
    return variant_root(run_root, job.env, job.encoder, job.scale, job.updates)/"train"/job.arm/f"seed{job.seed}"


@contextlib.contextmanager
def scoped_env(wanted: dict[str, str]):
    """临时把环境变量设成 wanted（规划在一个进程里读几个种子的检查点时用），退出时恢复。"""
    saved = {name: os.environ.get(name) for name in (*wanted, "PO_JEPA_SCALE")}
    try:
        os.environ.pop("PO_JEPA_SCALE", None)
        os.environ.update(wanted)
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _json(path: Path, value: dict) -> None:
    we.write_json_replace(path, value)


def _read(path: Path) -> dict:
    """读运行目录里的一份 JSON 记录。读不了、不是合法 JSON、顶层不是对象都报 RegistrationMismatch（命令行退出码 2；
    Codex WMS-b-fix1 P3：截断的 registration.json 以前是 JSONDecodeError，不走约定的退出码）。"""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RegistrationMismatch(f"{path} 读不出来：{error}") from error
    if type(value) is not dict:
        raise RegistrationMismatch(f"{path} 的顶层不是 JSON 对象")
    return value


# ---------------------------------------------------------------- 数据

@dataclass
class Data:
    store: bt.FeatureStore
    acts: bt.PreparedActions
    train: wn.WindowSpace
    selection: list[dict] | None


def load_data(out_root: Path, env: ev.EnvSpec, encoder: str, durations, *, with_selection: bool = True) -> Data:
    store = bt.FeatureStore(out_root, env, encoder, splits=bt.SPLITS if with_selection else ("train",))
    acts = bt.PreparedActions(out_root, env, store.index)
    train = wn.WindowSpace(wn.items(env, store.index, "train"))
    selection = wn.selection_windows(env, wn.WindowSpace(wn.items(env, store.index, "selection")), durations) \
        if with_selection else None
    return Data(store, acts, train, selection)


def step_batch(arm: str, data: Data, *, seed: int, step: int, schedule: Schedule, provenance: dict, device):
    """第 step 步的批：A1、A3 是 TrainingBatch；A6 是 (编号, clips, 10 维动作)。"""
    if arm == "jepa_wm":
        clips = wn.training_clips(data.train, seed=seed, step=step, batch=schedule.microbatch)
        ids, feats, acts = bt.load_clips(clips, data.store, data.acts)
        return ids, feats.to(device), acts.to(device)
    windows = wn.training_windows(data.train, seed=seed, step=step, batch=schedule.microbatch, durations=schedule.durations)
    return bt.make_batch(windows, data.store, data.acts, provenance, device)


def _step(arm: str, model, optimizer, batch, loss, completed: int, action_mechanism: str):
    """一步训练，返回 TrainingStepResult。动作机制开关（arms.ACTION_MECHANISMS）在这里分支；现在只有 off。"""
    if action_mechanism != "off":
        raise ValueError(f"action mechanism {action_mechanism!r} is not implemented")
    model.train()
    if arm == "jepa_wm":
        from po_jepa.runtime import ac_training
        _, clips, actions = batch
        result, _ = ac_training.train_step(arms.CONDITION[arm], model.ac, optimizer, clips, actions, loss, completed)
        return result
    return comparison.condition_step(arms.CONDITION[arm], model, optimizer, batch, loss, completed)


# ---------------------------------------------------------------- 标定

def sigma_z(data: Data, cfg: dict) -> dict:
    cal = cfg["calibration"]
    train_items = [it for it in data.train.items if it.phase == 0]
    n = cal["sigma_z_ids"]
    if len(train_items) < n:
        raise ValueError(f"σ_z 要 {n} 条训练轨迹，只有 {len(train_items)} 条")
    chosen = [train_items[int(i*len(train_items)/n)] for i in range(n)]
    g = torch.Generator().manual_seed(cfg["model"]["graph"]["q_seed"])
    u, r = torch.linalg.qr(torch.randn(1408, cfg["model"]["graph"]["q_dim"], generator=g, dtype=torch.float64))
    q = (u*torch.where(r.diagonal() < 0, -1., 1.)).T
    off = ~torch.eye(256, dtype=torch.bool)
    pairs, used = [], []
    for item in chosen:
        rows = sorted({0, item.rows//3, (2*item.rows)//3})
        for row in rows:
            z = data.store.rows(item, [row])[0].double()@q.T
            pairs.append((z[:, None]-z[None]).square().sum(-1)[off])
        used.append(dict(stem=item.stem, rows=rows))
    pairs = torch.cat(pairs)
    return dict(sigma_z=float(pairs.median().sqrt()), sigma_z_rows=used,
                featsq_quantiles_5_50_95=[float(pairs.quantile(x)) for x in (.05, .5, .95)])


def calibrate(run_root: Path, out_root: Path, *, env: str, encoder: str, scale: str, updates: int, device="cpu",
              schedule: Schedule | None = None, pretrain_updates: int | None = None, batches: int | None = None) -> dict:
    """schedule、pretrain_updates、batches 只给测试用（正式运行全从协议读；实际用的值写进 calibration.json）。"""
    spec = ev.get(env)
    arms.apply_env(scale, updates, CALIBRATION_SEED)
    out = variant_root(run_root, env, encoder, scale, updates)/"calibration"
    if (out/"COMPLETE.json").exists():
        raise SystemExit(f"{out} 已经标定完（不覆盖）；要重标请换 --run-root")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    cfg0 = arms.protocol(spec, None)
    schedule = schedule or schedule_from_protocol(cfg0)
    data = load_data(out_root, spec, encoder, schedule.durations, with_selection=False)
    sig = sigma_z(data, cfg0)
    cfg = arms.protocol(spec, dict(sigma_z=sig["sigma_z"]))
    model = arms.build_po(cfg, device)
    loss = arms.loss_config(cfg, arms.CALIBRATION_CONDITION)
    provenance = bt.training_provenance(data.store, arms.protocol_sha256(cfg))
    cal = cfg["calibration"]
    pre = int(cal["pretrain_updates"]) if pretrain_updates is None else pretrain_updates
    count = int(cal["batches"]) if batches is None else batches
    rho = float(cal["rho"])

    def batch(step):
        return step_batch("lf", data, seed=CALIBRATION_SEED, step=step, schedule=schedule, provenance=provenance, device=device)

    model.train()
    optimizer = comparison.make_optimizer(model)
    history = []
    for step in range(pre):
        result = rt.train_step(model, optimizer, batch(step), loss_config=loss, completed_steps=step, condition="no_consistency")
        history.append(dict(step=result.completed_steps, grad_norm_before_clip=result.grad_norm, **result.loss_values))
    rows = [rt.consistency_gradient_norms(model, batch(pre+i), loss_config=loss, step=pre+i) for i in range(count)]
    median = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    if not median["grad_space"] > 0:
        raise ValueError(f"median grad_space = {median['grad_space']!r}：λ_s 的分母为 0")
    space = rho*median["grad_jepa"]/median["grad_space"]
    if not (space > 0 and math.isfinite(space)):
        raise ValueError("calibrated λ_s must be finite and positive")
    result = dict(schema=CALIBRATION_SCHEMA, env=env, encoder=encoder, scale=scale, updates=updates, seed=CALIBRATION_SEED,
                  protocol_sha256=arms.protocol_sha256(cfg),
                  variant=arms.variant_tag(scale, updates), env_flags=arms.flag_env(scale, updates, CALIBRATION_SEED),
                  sigma_z=sig["sigma_z"], time_weight=0., space_weight=space, rho=rho, time_consistency="structure",
                  sigma=sig, pretrain_updates=pre, batches=count, schedule=asdict(schedule), median=median, per_batch=rows, pretrain_history=history,
                  be_action_norm_bound=cfg["model"]["dynamics"].get("action_norm_bound"),
                  index_sha256=data.store.index_sha256, train_manifest_sha256=data.store.manifest_sha256["train"],
                  encoder_identity=data.store.encoder_identity, sources=bt.source_hashes(), evidence_role=provenance["evidence_role"])
    _json(out/"calibration.json", result)
    _json(out/"COMPLETE.json", dict(calibration_sha256=cache.file_sha(out/"calibration.json")))
    return result


def read_calibration(run_root: Path, env: str, encoder: str, scale: str, updates: int) -> tuple[dict, dict, str]:
    """→ (三个标定值, 完整标定记录, calibration.json 的 SHA)。这里只核文件本身和作业键；记录里的数据、编码器、源码、协议
    来源由 check_calibration 在数据读进来以后核（Codex WMS-b-r1 P1-1）。"""
    out = variant_root(run_root, env, encoder, scale, updates)/"calibration"
    if not (out/"COMPLETE.json").exists():
        raise SystemExit(f"{out} 还没标定完：先跑 calibrate（同一 --env --encoder --scale --updates）")
    sha = cache.file_sha(out/"calibration.json")
    if _read(out/"COMPLETE.json").get("calibration_sha256") != sha:
        raise ValueError(f"{out}/calibration.json 和 COMPLETE.json 记的 SHA 不同")
    cal = _read(out/"calibration.json")
    wanted = dict(schema=CALIBRATION_SCHEMA, env=env, encoder=encoder, scale=scale, updates=updates, seed=CALIBRATION_SEED,
                  variant=arms.variant_tag(scale, updates), time_consistency="structure")
    bad = [k for k, v in wanted.items() if cal.get(k) != v]
    if bad:
        raise RegistrationMismatch(f"{out}/calibration.json 不是这个环境、编码器、档位、步数的标定（不同的键：{', '.join(bad)}）")
    return dict(sigma_z=cal["sigma_z"], time_weight=cal["time_weight"], space_weight=cal["space_weight"]), cal, sha


def check_calibration(record: dict, *, env: ev.EnvSpec, scale: str, updates: int, data: Data, schedule: Schedule,
                      formal: bool) -> None:
    """标定记录必须是在“现在这份训练数据、编码器、源码、协议”上标的，否则 σ_z、λ_s 不适用，拒绝训练（Codex WMS-b-r1 P1-1）。

    训练种子 1704、1705 共用种子 1703 的标定，所以协议按标定种子的环境重算（种子进协议）。formal（没有测试用的 schedule
    覆盖）时还要求预训练步数、批数、ρ 就是协议里的值。不一致时要在新的 --run-root 里重新 calibrate。"""
    flags = arms.flag_env(scale, updates, CALIBRATION_SEED)
    with scoped_env(flags):
        cfg = arms.protocol(env, dict(sigma_z=record["sigma_z"]))
    wanted = dict(env_flags=flags, protocol_sha256=arms.protocol_sha256(cfg), index_sha256=data.store.index_sha256,
                  train_manifest_sha256=data.store.manifest_sha256["train"], encoder_identity=data.store.encoder_identity,
                  sources=bt.source_hashes(), schedule=asdict(schedule),
                  be_action_norm_bound=cfg["model"]["dynamics"].get("action_norm_bound"))
    if formal:
        cal = cfg["calibration"]
        wanted.update(pretrain_updates=int(cal["pretrain_updates"]), batches=int(cal["batches"]), rho=float(cal["rho"]))
    wanted = json.loads(json.dumps(wanted))
    bad = [k for k, v in wanted.items() if record.get(k) != v]
    if bad:
        raise RegistrationMismatch("标定记录和当前的数据、编码器、源码或协议不同（不同的键：" + ", ".join(bad) +
                                   "）：σ_z、λ_s 不能沿用，换 --run-root 重新 calibrate")


# ---------------------------------------------------------------- 验证

@torch.no_grad()
def validate(model, data: Data, loss, provenance: dict, device, step: int) -> dict:
    """选择集窗口上的 future_jepa_distance：按时长分组、每组每 EVAL_CHUNK 个一批，返回 {step, mean, by_duration}。"""
    was = model.training
    model.eval()
    values: dict[int, list[float]] = {}
    try:
        for d in sorted({w["duration"] for w in data.selection}):
            group = [w for w in data.selection if w["duration"] == d]
            for i in range(0, len(group), EVAL_CHUNK):
                batch = bt.make_batch(group[i:i+EVAL_CHUNK], data.store, data.acts, provenance, device)
                pred = model(batch.raw_z, batch.controls, batch.duration, batch.transfer.source)
                per = jepa_distance(pred.float(), batch.raw_target, config=loss).per_sample
                if not torch.isfinite(per).all():
                    raise ValueError(f"nonfinite validation distance at step {step}")
                values.setdefault(d, []).extend(float(v) for v in per.cpu())
    finally:
        model.train(was)
    every = [v for vs in values.values() for v in vs]
    return dict(step=int(step), mean=float(sum(every)/len(every)), windows=len(every),
                by_duration={str(d): float(sum(v)/len(v)) for d, v in values.items()})


# ---------------------------------------------------------------- 检查点

def _cpu(tree):
    if isinstance(tree, torch.Tensor):
        return tree.detach().cpu().clone()
    if isinstance(tree, dict):
        return {k: _cpu(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_cpu(v) for v in tree)
    return tree


def save_checkpoint(path: Path, *, model, optimizer, step: int, validations: list, registration_sha256: str) -> str:
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    torch.save(dict(schema=CHECKPOINT_SCHEMA, step=int(step), registration_sha256=registration_sha256,
                    model_state=_cpu(model.state_dict()), optimizer_state=_cpu(optimizer.state_dict()),
                    validations=json.loads(json.dumps(validations))), tmp)
    tmp.replace(path)
    return cache.file_sha(path)


def load_checkpoint(path: Path, *, model, optimizer, registration_sha256: str, device) -> tuple[int, list]:
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("schema") != CHECKPOINT_SCHEMA or state.get("registration_sha256") != registration_sha256:
        raise RegistrationMismatch(f"{path} 不是这份登记下的检查点")
    model.load_state_dict(state["model_state"])
    model.to(device)
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_state"])
    return int(state["step"]), list(state["validations"])


def _latest(directory: Path) -> Path | None:
    best, best_step = None, -1
    for p in Path(directory).glob("*.pt"):
        try:
            step = int(torch.load(p, map_location="cpu", weights_only=True)["step"])
        except Exception as error:   # 写一半的文件（.partial 改名前）不会出现在这里；坏文件直接报错
            raise ValueError(f"unreadable checkpoint {p}: {error}") from error
        if step > best_step or (step == best_step and p.name != "resume.pt"):
            best, best_step = p, step
    return best


# ---------------------------------------------------------------- 训练

_STOP = {"flag": False}


def _on_signal(signum, frame):
    _STOP["flag"] = True


def registration_for(job: Job, cfg: dict, cal: dict, cal_sha: str, data: Data, schedule: Schedule, info: dict,
                     initial_hash: str) -> dict:
    return dict(schema=REGISTRATION_SCHEMA, job=asdict(job), condition=arms.CONDITION[job.arm],
                variant=arms.variant_tag(job.scale, job.updates), env_flags=arms.flag_env(job.scale, job.updates, job.seed),
                protocol_sha256=arms.protocol_sha256(cfg), calibration=cal, calibration_sha256=cal_sha,
                index_sha256=data.store.index_sha256, manifest_sha256=data.store.manifest_sha256,
                encoder_identity=data.store.encoder_identity,
                selection_windows_sha256=wn.list_sha256(data.selection), selection_windows=len(data.selection),
                schedule=asdict(schedule), model=json.loads(json.dumps(info)), initial_model_sha256=initial_hash,
                be_action_norm_bound=cfg["model"]["dynamics"].get("action_norm_bound"),
                control_spec=asdict(ev.control_spec(ev.get(job.env))), sources=bt.source_hashes(),
                upstream_commit=ev.UPSTREAM_COMMIT)


def train(run_root: Path, out_root: Path, job: Job, *, device="cpu", time_limit_minutes: float | None = None,
          schedule: Schedule | None = None, stop_after: int | None = None) -> int:
    """跑（或续跑）一个训练任务，返回退出码。schedule 只给测试用（正式运行从协议读）；stop_after 模拟到时长上限（测试）。"""
    spec = ev.get(job.env)
    arms.apply_env(job.scale, job.updates, job.seed)
    device = torch.device(device)
    out = job_dir(run_root, job)
    formal = schedule is None
    cal, cal_record, cal_sha = read_calibration(run_root, job.env, job.encoder, job.scale, job.updates)
    cfg = arms.protocol(spec, cal)
    schedule = schedule or schedule_from_protocol(cfg)
    data = load_data(out_root, spec, job.encoder, schedule.durations)
    check_calibration(cal_record, env=spec, scale=job.scale, updates=job.updates, data=data, schedule=schedule, formal=formal)
    model, info = arms.build(job.arm, cfg, device)
    initial_hash = arms.model_hash(model)
    loss = arms.loss_config(cfg, arms.CONDITION[job.arm])
    optimizer = arms.make_optimizer(job.arm, model)
    provenance = bt.training_provenance(data.store, arms.protocol_sha256(cfg))
    registration = registration_for(job, cfg, cal, cal_sha, data, schedule, info, initial_hash)
    reg_path = out/"registration.json"
    if reg_path.exists():
        if _read(reg_path) != json.loads(json.dumps(registration)):
            raise RegistrationMismatch(f"{reg_path} 和按当前代码、配置、数据重算的登记不同")
    elif (out/"COMPLETE.json").exists():
        raise RegistrationMismatch(f"{out} 有 COMPLETE.json 却没有 registration.json")
    else:
        out.mkdir(parents=True, exist_ok=True)
        _json(reg_path, registration)
    if (out/"COMPLETE.json").exists():           # 已完成：登记重算过了，再核 COMPLETE → selection → 检查点（Codex WMS-b-r1 P2）
        verify_complete(out)
        return EXIT_DONE
    reg_sha = cache.file_sha(reg_path)
    ckdir = out/"checkpoints"
    ckdir.mkdir(exist_ok=True)
    latest = _latest(ckdir)
    if latest is None:
        completed, validations = 0, [validate(model, data, loss, provenance, device, 0)]
        save_checkpoint(ckdir/"step-000000.pt", model=model, optimizer=optimizer, step=0, validations=validations,
                        registration_sha256=reg_sha)
    else:
        completed, validations = load_checkpoint(latest, model=model, optimizer=optimizer, registration_sha256=reg_sha,
                                                 device=device)
    with open(out/"train-log.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(dict(event="start", step=completed, time=time.time())) + "\n")
    _STOP["flag"] = False
    handlers = {}
    for sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
        if sig is not None:
            handlers[sig] = signal.signal(sig, _on_signal)
    deadline = None if time_limit_minutes is None else time.time() + 60*time_limit_minutes
    started = completed
    try:
        stopped_early = bool(validations) and validations[-1]["step"] == completed and completed > 0 and \
            comparison.early_stop_decision(validations, schedule.updates, schedule.early_stopping)["stop"]
        while completed < schedule.updates and not stopped_early:
            if _STOP["flag"] or (deadline is not None and time.time() > deadline) or \
                    (stop_after is not None and completed - started >= stop_after):
                save_checkpoint(ckdir/"resume.pt", model=model, optimizer=optimizer, step=completed,
                                validations=validations, registration_sha256=reg_sha)
                return EXIT_REQUEUE
            batch = step_batch(job.arm, data, seed=job.seed, step=completed, schedule=schedule, provenance=provenance,
                               device=device)
            result = _step(job.arm, model, optimizer, batch, loss, completed, job.action_mechanism)
            completed = result.completed_steps
            if completed % LOG_EVERY == 0 or completed == schedule.updates:
                with open(out/"train-log.jsonl", "a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(step=completed, grad_norm=result.grad_norm, **result.loss_values)) + "\n")
            if completed % schedule.interval == 0 or completed == schedule.updates:
                validations.append(validate(model, data, loss, provenance, device, completed))
                save_checkpoint(ckdir/f"step-{completed:06d}.pt", model=model, optimizer=optimizer, step=completed,
                                validations=validations, registration_sha256=reg_sha)
                stopped_early = comparison.early_stop_decision(validations, schedule.updates, schedule.early_stopping)["stop"]
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    (ckdir/"resume.pt").unlink(missing_ok=True)
    best = comparison.best_validation(validations)
    path = ckdir/f"step-{best['step']:06d}.pt"
    selection = dict(schema=SELECTION_SCHEMA, rule="minimum mean selection-window future_jepa_distance, ties earlier step",
                     selected_step=best["step"], selected_mean=best["mean"], checkpoint=path.name,
                     checkpoint_sha256=cache.file_sha(path), completed_steps=completed, stopped_early=completed < schedule.updates,
                     registration_sha256=reg_sha, validations=validations)
    _json(out/"selection.json", selection)
    _json(out/"report.json", dict(job=asdict(job), selected_step=best["step"], selected_mean=best["mean"],
                                  completed_steps=completed, validations=len(validations), model=info))
    _json(out/"COMPLETE.json", dict(selection_sha256=cache.file_sha(out/"selection.json"), registration_sha256=reg_sha))
    return EXIT_DONE


# ---------------------------------------------------------------- 规划加载（WMS-c 调用）

def verify_complete(run_dir: Path) -> tuple[dict, dict, str, Path]:
    """完成的任务目录的摘要链：COMPLETE.json → registration.json、selection.json → 选中的检查点。缺文件或对不上都拒绝。
    → (登记, 选点记录, 登记 SHA, 检查点路径)。"""
    run_dir = Path(run_dir)
    names = ("COMPLETE.json", "registration.json", "selection.json")
    missing = [n for n in names if not (run_dir/n).is_file()]
    if missing:
        raise RegistrationMismatch(f"{run_dir} 缺 {', '.join(missing)}" + ("（还没训练完）" if "COMPLETE.json" in missing else ""))
    complete, registration, selection = (_read(run_dir/n) for n in names)
    reg_sha = cache.file_sha(run_dir/"registration.json")
    if (complete.get("registration_sha256") != reg_sha
            or complete.get("selection_sha256") != cache.file_sha(run_dir/"selection.json")):
        raise RegistrationMismatch(f"{run_dir}：COMPLETE.json 和登记、选点文件的 SHA 对不上")
    if selection.get("schema") != SELECTION_SCHEMA or selection.get("registration_sha256") != reg_sha:
        raise RegistrationMismatch(f"{run_dir}/selection.json 不是这份登记下的选点记录")
    path = run_dir/"checkpoints"/str(selection.get("checkpoint"))
    if not path.is_file() or cache.file_sha(path) != selection.get("checkpoint_sha256"):
        raise RegistrationMismatch(f"{path} 不存在，或和 selection.json 记的 SHA 不同")
    return registration, selection, reg_sha, path


def load_for_planning(arm: str, run_dir: Path, device) -> tuple[torch.nn.Module, dict]:
    """读一个完成的训练任务目录的选中检查点 → (eval、不求梯度的模型, 身份)。arm ∈ {"lf", "tf", "jepa_wm"}。
    模型前向统一是 model(raw [B,256,1408], controls, duration [B], grid) → [B,256,1408]。"""
    run_dir = Path(run_dir)
    registration, selection, reg_sha, path = verify_complete(run_dir)
    job = Job(**registration["job"])
    if job.arm != arm:
        raise ValueError(f"{run_dir} 是 {job.arm} 臂，不是 {arm}")
    if registration.get("sources") != bt.source_hashes():     # 初始权重哈希管不到前向、动作处理的改动（Codex WMS-b-r1 P1-2）
        changed = sorted(k for k in {*registration.get("sources", {}), *bt.source_hashes()}
                         if registration.get("sources", {}).get(k) != bt.source_hashes().get(k))
        raise RegistrationMismatch("训练时登记的源码和当前源码不同（" + ", ".join(changed) + "）：在训练时的提交上做规划")
    with scoped_env(arms.flag_env(job.scale, job.updates, job.seed)):
        cfg = arms.protocol(ev.get(job.env), registration["calibration"])
        if arms.protocol_sha256(cfg) != registration["protocol_sha256"]:
            raise RegistrationMismatch("按当前代码重算的协议和训练时登记的不同")
        model, _ = arms.build(arm, cfg, torch.device(device))
        if arms.model_hash(model) != registration["initial_model_sha256"]:
            raise RegistrationMismatch("按当前代码重建的初始权重和训练时登记的不同")
        load_checkpoint(path, model=model, optimizer=None, registration_sha256=reg_sha, device=torch.device(device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    identity = dict(arm=arm, condition=arms.CONDITION[arm], env=job.env, encoder=job.encoder, scale=job.scale,
                    updates=job.updates, seed=job.seed, action_mechanism=job.action_mechanism,
                    selected_step=selection["selected_step"], checkpoint_sha256=selection["checkpoint_sha256"],
                    registration_sha256=reg_sha, protocol_sha256=registration["protocol_sha256"],
                    calibration_sha256=registration["calibration_sha256"],
                    sources_sha256=hashlib.sha256(json.dumps(registration["sources"], sort_keys=True).encode()).hexdigest(),
                    encoder_identity=registration["encoder_identity"])
    return model, identity


# ---------------------------------------------------------------- 命令行

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("calibrate", "train"))
    p.add_argument("--env", required=True, choices=sorted(ev.ENVS))
    p.add_argument("--out-root", type=Path, required=True, help="WMS-a 的 --out-root（prepared/ 和特征）")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--encoder", required=True, choices=(*we.ENCODERS, we.FAKE))
    p.add_argument("--scale", required=True, choices=arms.SCALES)
    p.add_argument("--updates", type=int, required=True, choices=arms.UPDATES)
    p.add_argument("--arm", choices=arms.ARMS)
    p.add_argument("--seed", type=int, choices=arms.SEEDS)
    p.add_argument("--action-mechanism", default="off", choices=arms.ACTION_MECHANISMS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--time-limit-minutes", type=float)
    a = p.parse_args(argv)
    if a.command == "calibrate":
        if a.arm or a.seed:
            p.error("calibrate 不带 --arm、--seed（种子固定 1703，三臂共用）")
        result = calibrate(a.run_root, a.out_root, env=a.env, encoder=a.encoder, scale=a.scale, updates=a.updates, device=a.device)
        print(json.dumps(dict(sigma_z=result["sigma_z"], space_weight=result["space_weight"]), ensure_ascii=False))
        return EXIT_DONE
    if a.arm is None or a.seed is None:
        p.error("train 要 --arm 和 --seed")
    job = Job(a.env, a.encoder, a.scale, a.updates, a.seed, a.arm, a.action_mechanism)
    try:
        return train(a.run_root, a.out_root, job, device=a.device, time_limit_minutes=a.time_limit_minutes)
    except RegistrationMismatch as error:
        print(f"登记对不上：{error}", file=sys.stderr)
        return EXIT_REGISTRATION


if __name__ == "__main__":
    sys.exit(main())
