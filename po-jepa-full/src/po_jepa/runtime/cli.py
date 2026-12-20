"""统一命令行：检查、训练、显式续训、评价或完整运行。"""
import argparse
from pathlib import Path


def main(argv=None):
    """help不读缓存、不构造模型；真实工作仅在显式子命令后执行。"""
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command,help_text in (('check','核依赖、设备、完整梯度、100更新及400窗成本'),('train','预检后训练三个条件'),
        ('resume','从明确旧训练目录恢复到新目录，不覆盖失败证据'),
        ('evaluate','只评价已完成训练的选中点'),('run','预检、训练、留出评价全部顺序执行'),
        ('calibrate','v6：先只用 JEPA 预训练若干步，再按梯度比标定一致性权重 lambda_t/lambda_s'),
        ('sweep','v6：种子1703上按 rho_grid 各训练一次 full，按验证集选 rho 并写入 v4.yaml'),
        ('transfer','v7：用基础场景上训练好的模型，在换了调节项的测试集上评测（分布外）'),
        ('equal-step','v7.1：把一个条件截到 po_jepa_full 实际训练的步数，取截断内的最好验证点，在测试集上评测')):
        task=sub.add_parser(command,help=help_text)
        task.add_argument('--features-root',type=Path,required=True,help='交接包内已包含的冻结特征缓存根目录')
        task.add_argument('--device',default='cuda:0',help='4090/A100的显式cuda:N')
        task.add_argument('--output',type=Path,required=True,help='必须不存在的新结果目录')
        task.add_argument('--seed',type=int,choices=(1703,1704,1705,1706,1707,2703,2704),default=1703,help='v6：预登记的模型初始化/查询序列种子；P2：2703、2704 只给学习曲线；1706、1707 保留种子')
        task.add_argument('--condition',default=None,help='v7：run/resume/evaluate 每次只跑一个条件（见 runtime/v7jobs.py）')
        if command=='evaluate':task.add_argument('--training-run',type=Path,required=True)
        if command=='transfer':
            task.add_argument('--training-run',type=Path,help='基础场景上的任务目录（identity 不需要）')
            task.add_argument('--test-variant',required=True,help='测试集的调节项，例如 gain=2')
        if command=='equal-step':
            task.add_argument('--training-run',type=Path,required=True,help='要截断的条件的任务目录')
            task.add_argument('--limit-run',type=Path,required=True,help='po_jepa_full 的任务目录（取它实际训练的步数）')
        if command=='resume':task.add_argument('--resume-from',type=Path,required=True,help='旧结果/run/training目录；仅支持同版源码与环境')
    args=parser.parse_args(argv)
    from .checks import RESERVED_SEEDS
    if args.seed in RESERVED_SEEDS and args.command not in ('run','resume','evaluate','transfer'):
        # P2-fix1（Codex P2-1 P2）：子进程入口和 run.py 同样限制保留种子
        parser.error(f'保留种子 {", ".join(map(str,RESERVED_SEEDS))} 只给 run/resume/evaluate/transfer')
    import os
    if os.environ.get('PO_JEPA_THREADS'):
        # P2：每个进程的 CPU 线程数（vast 上多进程同卡时 CPU 线程超配使 GPU 利用率只有 1.8%，2026-12-19 实测）；run.py --threads 设
        import torch
        n=int(os.environ['PO_JEPA_THREADS']);torch.set_num_threads(n)
        if torch.get_num_interop_threads()!=max(1,min(n,4)):
            try:torch.set_num_interop_threads(max(1,min(n,4)))
            except RuntimeError:pass
    from .checks import SEED_ENV
    os.environ[SEED_ENV]=str(args.seed)
    from .workflow import execute
    return execute(args)


if __name__=='__main__':raise SystemExit(main())
