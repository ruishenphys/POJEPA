/* Strings shared by every page: nav, status badges, UI. One entry per key: { en: "...", zh: "..." }. */
SITE.add({
  "ui.lang_aria":    { en: "Switch language to Chinese", zh: "切换到英文" },
  "ui.skip":         { en: "Skip to content", zh: "跳到正文" },
  "ui.copy":         { en: "Copy", zh: "复制" },
  "ui.coming_soon":  { en: "Coming soon", zh: "即将补充" },
  "ui.back_home":    { en: "Back to project page", zh: "返回项目主页" },
  "ui.footer":       { en: "Working draft of a paper in preparation. Numbers and figures may change before the paper is final.",
                       zh: "论文工作稿，定稿前数字和图都可能变化。" },

  "status.ok":   { en: "ready", zh: "已完成" },
  "status.wip":  { en: "in progress", zh: "进行中" },
  "status.soon": { en: "coming soon", zh: "即将补充" },

  "nav.method":     { en: "Method", zh: "方法" },
  "nav.dataset":    { en: "Dataset", zh: "数据集" },
  "nav.simulator":  { en: "Simulator", zh: "沙盒仿真器" },
  "nav.exam":       { en: "Exam", zh: "考卷" },
  "nav.results":    { en: "Results", zh: "主要结果" },
  "nav.action-use": { en: "Action use", zh: "动作使用诊断" },
  "nav.ablations":  { en: "Ablations", zh: "消融" },

  "tile.method":     { en: "PO-JEPA: architecture, losses, training.", zh: "PO-JEPA：结构、损失、训练。" },
  "tile.dataset":    { en: "17 classical-mechanics scenes in textbook order (sketched above: tilting table, collision, spring, pendulum), each with sample videos.", zh: "按教材顺序排的 17 个经典力学场景（上图示意：倾斜桌面、碰撞、弹簧、单摆），每个都有样例视频。" },
  "tile.simulator":  { en: "Interactive MuJoCo tabletop sandbox: pushes, collisions, paired rollouts.", zh: "可交互的 MuJoCo 桌面沙盒：推、碰撞、成对样本。" },
  "tile.exam": { en: "How predictions are scored. Above: an illustration of the scoring on a pendulum, not a PO-JEPA result. Black dot = truth; blue ring = an equation-based reference; red ring = a simple linear baseline.", zh: "预测怎么判分。上图是用单摆演示判分方法，不是 PO-JEPA 的结果。黑点是真值；蓝圈是按方程算的参照；红圈是简单的线性基线。" },
  "tile.results":    { en: "Main results across systems and baselines.", zh: "各系统、各基线上的主要结果。" },
  "tile.action-use": { en: "Does the model actually use the actions? Diagnostics.", zh: "模型是否真的用上了动作：诊断。" },
  "tile.ablations":  { en: "Which components matter.", zh: "哪些部件起作用。" }
});
