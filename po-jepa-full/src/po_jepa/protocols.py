"""S21b 评测协议（v8）：训练只在基础场景上，测试按协议换调节项。写法参照 CausalWorld（Ahmed et al., ICLR 2021）：
每个协议只动一类变量，最后一个协议把几类叠起来；每个协议在同一批测试轨迹上评。

这里是协议的唯一来源：tools/make_v8_jobs.py 的分布外评测任务、DATASET.md 的协议表（tools/protocol_table.py 生成）、
测试都从这里取。v7 的分布外测试表（tools/make_v7_jobs.py 的 TEST_VARIANTS，仿真补跑也在用）不改；它的 30 个调节项
在 double_well、van_der_pol、multi_particle、advection_diffusion 上正好是这里对应协议的“标准档”，这四个场景 v7 已经编码的
变体测试集可以直接复用。landscape 从 2026-12-05 起基础场景换成 depth=0.25,drive=2（见下），v7 的地形测试集不能给 v8 复用。

2026-12-05 场景修正（unified-plan/scenes/2026-12-05_scene-fixes-spec.md）：三个场景的默认数据里名字说的物理几乎不发生，
改了基础场景的写法（12 场景基准的定义）：
- landscape~depth=0.25,drive=2,shape=multi_well：原来 depth=1 时 100 条里 0 次越阱、动作几乎改不了终点；
- push~policy=goal：随机策略下方块动的窗口只有 3–12%；
- spring_chain~drive=3（两帧写法 spring_chain~drive=3,tubelet=pair）：原来动作对质点只改 1–2 像素。
drive 是场景自己的动作驱动强度（variants.PARAMS），不用 gain：gain 是 P4 那根轴，写进基础场景会和 P4 撞车。
基础场景里已有的调节项被协议改档的（landscape 的 depth、push 的 policy）登记在 REBASED，merged 只放行这几个；
对应的档位按新基础重新定（倍数不变，见 P1、P2、P7）。

强度三档：轻、标准、重。分布外评测（make_v8_jobs --stage variants）只评标准档；强度曲线（--stage strength）评轻档和重档。
有的协议只有两档（延迟只能取整数 tick；采集策略只有 mixed、goal 两种）。某个场景不适用的协议（variants.validate 会拒绝的，
例如场方程没有光点、push 不加过程噪声）在表里是空的，不评。

S25a：五个二阶场景（SECOND_ORDER_SCENES）加进协议（P1、P2 各自的物理参数档位，其余通用协议照 variants.validate 适用），
ALL_SCENES = SCENES + SECOND_ORDER_SCENES。SCENES（7 个一阶场景）和它的测试格不变。

S25b 第二段之三（S25b4）：二阶场景按两帧编码并进默认任务表。PAIR_SCENES 是 `<场景>~tubelet=pair`，
DEFAULT_SCENES = SCENES + PAIR_SCENES（12 个，make_v8_jobs 的默认）。二阶场景的测试格和单帧复制时一样（validate 对两种
tubelet 接受同一组调节项，测试核），测试数据集是 merged(<场景>~tubelet=pair, 测试项)，名字里带 tubelet=pair，所以编码、
特征目录、评测都是两帧的。不带 tubelet=pair 的二阶场景（ALL_SCENES 里的写法）仍能显式 --scenes 排，是“看不到速度”的单帧
复制对照。
"""
from dataclasses import dataclass

from . import datasets, variants

LEVELS = ("轻", "标准", "重")
# v8 的 7 个基础场景（训练场景）：v7 的 5 个 + S20 的两个新场景。2026-12-05：landscape 改成 depth=0.25,drive=2
# （多势阱地形，和 v7 不同），push 改成 goal 策略（见文件头）。写法都是 variants.format 的规范顺序（测试核）
SCENES = ("double_well", "van_der_pol", "multi_particle", "advection_diffusion", "landscape~depth=0.25,drive=2,shape=multi_well",
          "gray_scott", "push~policy=goal")
# S25a：二阶场景（S23b 登记，序号 7–11）的系统名。只当系统名用（按系统名查表、比较）；场景串用下面的 SECOND_ORDER_SCENES
SECOND_ORDER_SYSTEMS = ("pendulum", "bouncing_balls", "wave", "cart_pole", "spring_chain")
# 二阶场景的单帧复制（dup）写法：对照，make_v8_jobs 要显式 --scenes 才排（见文件头）。2026-12-05：spring_chain 带 drive=3
SECOND_ORDER_SCENES = ("pendulum", "bouncing_balls", "wave", "cart_pole", "spring_chain~drive=3")
ALL_SCENES = SCENES+SECOND_ORDER_SCENES
# S25b4：二阶场景的两帧编码写法（S25b 的调节项 tubelet=pair）；任务表默认 = 7 个一阶场景 + 这 5 个。按规范顺序拼
PAIR_SCENES = tuple(f"{system}~{variants.format(system, variants.parse(system, ','.join(x for x in (knobs, 'tubelet=pair') if x)))}"
                    for system, _, knobs in (s.partition("~") for s in SECOND_ORDER_SCENES))
DEFAULT_SCENES = SCENES+PAIR_SCENES
# make_v8_jobs --scenes 接受的场景：默认的 12 个，加上二阶场景的单帧复制对照
JOB_SCENES = DEFAULT_SCENES+SECOND_ORDER_SCENES
# S25d：时间采样测试集（S24b 的四个调节项；不进 P1–P13 的协议表，按帧评测走 runtime/timing_eval.py、tools/timing_eval.py）
TIMING_TESTS = ("fps=2", "fps=8", "fps=16", "jitter=0.4", "exposure=1", "switch_offset=0.5")
# S25e：空间采样测试集（S24c 的四个调节项；同样不进协议表，评测走 runtime/space_eval.py、tools/space_eval.py）。
# 相机三项都在 zoom=0.75 上叠：pan、drift 的效果相对 zoom=0.75 单独一项来读
SPACE_TESTS = ("resolution=192", "resolution=320", "resolution=384", "zoom=0.75", "pan=1,zoom=0.75", "drift=0.5,pan=1,zoom=0.75")


@dataclass(frozen=True)
class Protocol:
    id: str
    name: str
    group: str
    what: str
    # 场景（系统名）→ {档位: 调节项字符串}；同一协议在所有适用场景上用同一个通用调节项时，用 common 给出
    levels: dict


def _common(values: dict) -> dict:
    return {system: dict(values) for system in datasets.SYSTEMS}


PROTOCOLS = (
    Protocol("P1", "物理参数 A", "物理", "每个场景自己的第一个物理参数调大", {
        "double_well": {"轻": "coupling=0.4", "标准": "coupling=0.5", "重": "coupling=0.6"},
        "van_der_pol": {"轻": "mu=0.8", "标准": "mu=1", "重": "mu=1.5"},
        "multi_particle": {"轻": "repulsion=2", "标准": "repulsion=2.5", "重": "repulsion=3"},
        "advection_diffusion": {"轻": "diffusion=0.0005", "标准": "diffusion=0.001", "重": "diffusion=0.002"},
        # 2026-12-05：基础 depth 1 → 0.25，档位按同样的倍数（1.5/2/3 倍）重新定
        "landscape": {"轻": "depth=0.375", "标准": "depth=0.5", "重": "depth=0.75"},
        "gray_scott": {"轻": "feed=0.043", "标准": "feed=0.046", "重": "feed=0.05"},
        "push": {"轻": "mu_s=0.45", "标准": "mu_s=0.6", "重": "mu_s=0.9"},
        # S25a 二阶场景（Claude 定，Jerry 可以改；都在 variants.PARAMS 的范围里，S23a 的参数扫描覆盖）
        "pendulum": {"轻": "g_over_l=12", "标准": "g_over_l=14", "重": "g_over_l=16"},
        "bouncing_balls": {"轻": "drag=0.4", "标准": "drag=0.6", "重": "drag=1"},
        "wave": {"轻": "speed=0.2", "标准": "speed=0.25", "重": "speed=0.3"},
        "cart_pole": {"轻": "length=1.15", "标准": "length=1.25", "重": "length=1.4"},
        "spring_chain": {"轻": "stiffness=19", "标准": "stiffness=21", "重": "stiffness=25"},
    }),
    Protocol("P2", "物理参数 B", "物理", "第二个物理参数（只有一个参数的场景把它往另一边调）", {
        "double_well": {"轻": "tilt=0.1", "标准": "tilt=0.2", "重": "tilt=0.3"},
        "van_der_pol": {"轻": "mu=0.35", "标准": "mu=0.2", "重": "mu=0.1"},
        "multi_particle": {"轻": "trap=0.65", "标准": "trap=0.8", "重": "trap=1"},
        "advection_diffusion": {"轻": "flow=0.6", "标准": "flow=0.8", "重": "flow=1"},
        # 2026-12-05：基础 depth 0.25，按 0.75/0.5/0.25 倍往浅调；drive 是动作强度，和 P4 重复，不拿来当 P2
        "landscape": {"轻": "depth=0.1875", "标准": "depth=0.125", "重": "depth=0.0625"},
        "gray_scott": {"轻": "kill=0.061", "标准": "kill=0.062", "重": "kill=0.063"},
        "push": {"轻": "slope=0.1", "标准": "slope=0.2", "重": "slope=0.25"},
        "pendulum": {"轻": "damping=0.4", "标准": "damping=0.6", "重": "damping=1"},
        "bouncing_balls": {"轻": "restitution=0.8", "标准": "restitution=0.7", "重": "restitution=0.5"},
        "wave": {"轻": "damping=0.2", "标准": "damping=0.3", "重": "damping=0.5"},
        "cart_pole": {"轻": "mass_ratio=0.5", "标准": "mass_ratio=0.7", "重": "mass_ratio=1"},
        "spring_chain": {"轻": "damping=0.2", "标准": "damping=0.3", "重": "damping=0.5"},
    }),
    Protocol("P3", "过程噪声", "物理", "dq = f dt + σ dW（只用于粒子类 ODE 场景）",
             _common({"轻": "process_noise=0.05", "标准": "process_noise=0.1", "重": "process_noise=0.2"})),
    Protocol("P4", "执行增益", "执行", "执行动作 = 增益 × 下达动作（模型看不到）",
             _common({"轻": "gain=1.5", "标准": "gain=2", "重": "gain=3"})),
    Protocol("P5", "执行延迟", "执行", "执行动作晚若干 tick（模型看不到）",
             _common({"标准": "delay=1", "重": "delay=2"})),
    Protocol("P6", "执行饱和", "执行", "执行动作按分量截断到 [−s, s]（模型看不到）",
             _common({"轻": "saturation=0.4", "标准": "saturation=0.3", "重": "saturation=0.15"})),
    # 2026-12-05：push 的基础已是 goal，P7 换成一半随机（mixed）或随机（random）
    Protocol("P7", "采集策略", "动作分布", "测试轨迹的动作换成朝目标（goal）或一半朝目标（mixed）；基础已是 goal 的换成 mixed 或 random",
             {**_common({"轻": "policy=mixed", "标准": "policy=goal"}),
              "push": {"轻": "policy=mixed", "标准": "policy=random"}}),
    Protocol("P8", "外观", "观察", "背景和受控物体颜色",
             _common({"轻": "color=white", "标准": "background=checker,color=white", "重": "background=noise,color=blue"})),
    Protocol("P9", "静止干扰光点", "观察", "灰色干扰光点，不受控制",
             _common({"轻": "distractors=1", "标准": "distractors=2", "重": "distractors=4"})),
    Protocol("P10", "会动的干扰光点", "观察", "绕画面中心匀速转的灰色光点",
             _common({"轻": "movers=1", "标准": "movers=2", "重": "movers=4"})),
    Protocol("P11", "像素噪声", "观察", "每帧独立的高斯像素噪声（0–255 刻度）",
             _common({"轻": "pixel_noise=5", "标准": "pixel_noise=10", "重": "pixel_noise=20"})),
    Protocol("P12", "遮挡", "观察", "48×48 像素的静止遮挡块（部分可观测）",
             _common({"轻": "occluders=1", "标准": "occluders=2", "重": "occluders=3"})),
)


def _combined(system, level):
    """P13 组合：P1 + P4 + P8 的同一档叠在一起（物理 × 执行 × 观察）。P1 没有给档位的场景没有 P13（S25a 起每个登记的
    场景都有 P1 档位，这条留着防以后新登记的场景）。"""
    parts = [p.levels.get(system, {}).get(level) for p in PROTOCOLS if p.id in ("P1", "P4", "P8")]
    return None if None in parts else ",".join(parts)


PROTOCOLS = PROTOCOLS+(Protocol("P13", "组合", "组合", "P1、P4、P8 的同一档叠加", {
    system: {level: _combined(system, level) for level in LEVELS if _combined(system, level) is not None}
    for system in datasets.SYSTEMS}),)
BY_ID = {p.id: p for p in PROTOCOLS}


def split_scenes(text: str) -> list[str]:
    """逗号分隔的场景列表 → 场景串列表（make_v8_jobs --scenes）。2026-12-05 起基础场景的调节项里也有逗号
    （landscape~depth=0.25,drive=2,shape=multi_well），所以不带 “~” 而带 “=” 的一段是上一个场景的调节项，接回去。"""
    out = []
    for part in text.split(","):
        if not part:
            continue
        if "=" in part and "~" not in part:
            if not out or "~" not in out[-1]:
                raise ValueError(f"场景列表里的 {part} 前面没有带 ~ 的场景")
            out[-1] += ","+part
        else:
            out.append(part)
    return out


def system_of(scene: str) -> str:
    return scene.partition("~")[0]


# 2026-12-05：基础场景写了、协议又要改档的（系统，调节项）。只有这几个允许测试调节项覆盖基础调节项，其余照旧报错
# （例如基础写了 gain 再叠 P4，会悄悄把“执行增益”换成别的意思）
REBASED = frozenset({("landscape", "depth"), ("push", "policy")})


def merged(scene: str, extra: str) -> str:
    """基础场景的调节项叠上测试调节项，返回规范字符串。和 make_v7_jobs.merged 相同的规则（同名报错），
    只有 REBASED 里登记的（系统，调节项）由测试调节项覆盖基础调节项。"""
    system, _, base = scene.partition("~")
    items = dict(i.split("=", 1) for i in base.split(",") if i)
    for item in extra.split(","):
        name, _, value = item.partition("=")
        if name == "encoder":
            # ENC21：测试数据集的编码器只能从基础场景继承（基础场景是 V-JEPA 2 时 encoder 不在 items 里，同名报错拦不住）
            raise ValueError(f"测试调节项不能写 encoder：测试集沿用 {scene} 的编码器")
        if name in items and (system, name) not in REBASED:
            raise ValueError(f"{scene} 的基础调节项里已经有 {name}，测试调节项不能覆盖它")
        items[name] = value
    return variants.format(system, variants.parse(system, ",".join(f"{k}={v}" for k, v in items.items())))


def applicable(protocol: Protocol, scene: str, level: str) -> bool:
    """这个场景、这一档能不能评：协议有这一档，且叠上基础场景后 variants.validate 接受。"""
    text = protocol.levels.get(system_of(scene), {}).get(level)
    if text is None:
        return False
    try:
        merged(scene, text)
    except ValueError:
        return False
    return True


def tests(scene: str, levels=("标准",), ids=None) -> list[tuple[str, str, str]]:
    """→ [(协议号, 档位, 测试调节项字符串)]，按协议顺序、档位顺序；只列适用的。"""
    out = []
    for p in PROTOCOLS:
        if ids is not None and p.id not in ids:
            continue
        for level in LEVELS:
            if level in levels and applicable(p, scene, level):
                out.append((p.id, level, p.levels[system_of(scene)][level]))
    return out


def table() -> str:
    """DATASET.md 的协议表（Markdown，tools/protocol_table.py 写入）：一张协议总表，一张各场景物理参数的档位表。
    S25b4：适用与否按任务表默认的场景（DEFAULT_SCENES，二阶场景带 tubelet=pair）判断。"""
    def cell(protocol, system, level):
        return protocol.levels.get(system, {}).get(level)

    lines = ["| 协议 | 类别 | 变什么 | 轻 | 标准 | 重 | 不适用的场景 |", "|---|---|---|---|---|---|---|"]
    for p in PROTOCOLS:
        rows = {system_of(s): tuple(cell(p, system_of(s), level) for level in LEVELS) for s in DEFAULT_SCENES}
        same = set(rows.values())
        what = p.what
        if len(same) == 1:
            shown = [f"`{x}`" if x else "—" for x in next(iter(same))]
        elif p.id in ("P1", "P2", "P13"):
            shown = ["见下表"]*3
        else:
            # 2026-12-05：通用协议里个别场景另定档（push 的 P7）。表里给多数场景的档位，例外写在“变什么”后面
            common = max(same, key=lambda t: sum(r == t for r in rows.values()))
            shown = [f"`{x}`" if x else "—" for x in common]
            what += "".join(f"（`{m}`：" + "、".join(f"{lv} `{x}`" for lv, x in zip(LEVELS, t) if x) + "）"
                            for m, t in rows.items() if t != common)
        missing = [system_of(s) for s in DEFAULT_SCENES if not any(applicable(p, s, level) for level in LEVELS)]
        lines.append(f"| {p.id} {p.name} | {p.group} | {what} | " + " | ".join(shown) +
                     f" | {'、'.join(f'`{m}`' for m in missing) or '—'} |")
    lines += ["", "P1、P2 各场景的档位（P13 用 P1 的同一档）：", "",
              "| 场景 | P1 轻 | P1 标准 | P1 重 | P2 轻 | P2 标准 | P2 重 |", "|---|---|---|---|---|---|---|"]
    for s in DEFAULT_SCENES:
        row = [f"`{cell(BY_ID[i], system_of(s), level)}`" for i in ("P1", "P2") for level in LEVELS]
        lines.append(f"| `{system_of(s)}` | " + " | ".join(row) + " |")
    def counts(scenes):
        c = {level: sum(len(tests(s, (level,))) for s in scenes) for level in LEVELS}
        return f"标准档 {c['标准']} 个，轻档 {c['轻']} 个，重档 {c['重']} 个"
    example = PAIR_SCENES[0]
    lines += ["", f"适用的测试格：一阶 {len(SCENES)} 个场景合计{counts(SCENES)}；"
              f"二阶 {len(PAIR_SCENES)} 个场景合计{counts(PAIR_SCENES)}。两者都在任务表默认里（S25b4）。"
              "二阶场景在任务表里写成 `<场景>~tubelet=pair`（两帧编码，S25b），测试数据集是基础调节项叠上测试项，"
              f"所以也是两帧的，例如 P1 标准档 `{system_of(example)}~{merged(example, BY_ID['P1'].levels[system_of(example)]['标准'])}`。"
              f"不带 `tubelet=pair` 的单帧复制对照（{counts(SECOND_ORDER_SCENES)}，测试格相同）要显式 `make_v8_jobs.py --scenes` 才排。"
              "P0 分布内就是基础场景的测试段，不另编码。"]
    return "\n".join(lines)
