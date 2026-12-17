"""仅控制CPU单元测试的线程；生产入口及随机流不由此配置。"""
import pytest
import torch


@pytest.fixture(scope='session',autouse=True)
def cpu_test_threads():
    """减少小型CPU算例线程争用，结束后恢复；不改种子或生产线程设置。"""
    before=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture(autouse=True)
def strict_portable_default(monkeypatch):
    """C8：测试一律从严格模式（PO_JEPA_PORTABLE 未设）开始，不受跑测试的机器上残留的环境变量影响。"""
    monkeypatch.delenv('PO_JEPA_PORTABLE',raising=False)
    # C3：K 消融和补空间的变体开关同样不从外面带进来
    monkeypatch.delenv('PO_JEPA_MODES',raising=False)
    monkeypatch.delenv('PO_JEPA_COMPLEMENT',raising=False)
    # G14：一致性权重缩放同样不从外面带进来
    monkeypatch.delenv('PO_JEPA_TIME_WEIGHT_SCALE',raising=False)
    monkeypatch.delenv('PO_JEPA_SPACE_WEIGHT_SCALE',raising=False)
    # BE：限放大结构的开关同样不从外面带进来
    monkeypatch.delenv('PO_JEPA_BOUNDED_EXPANSION',raising=False)


@pytest.fixture(autouse=True)
def fresh_calibration_reads():
    """Prereg item 31(a): checks keeps the digests of the calibration files this process has read. Each test is its own run,
    so it starts with none (tests write and rewrite calibration files in temporary trees)."""
    from po_jepa.runtime import checks, v7jobs
    checks._CALIBRATION_READS.clear(); v7jobs._EVALUATION_SOURCES.clear()
    yield
    checks._CALIBRATION_READS.clear(); v7jobs._EVALUATION_SOURCES.clear()
