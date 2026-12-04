
from segstudio.training.worker import make_early_stop

class FakeTrainer:
    def __init__(self, metrics, epoch=5):
        self.metrics = metrics
        self.epoch = epoch
        self.stop = False


def metrics(p=0.9, r=0.9, m=0.8):
    return {
        "metrics/precision(B)": p,
        "metrics/recall(B)": r,
        "metrics/mAP50-95(B)": m,
    }


def test_early_stop_requires_all_targets():
    cb = make_early_stop(0.9, 0.9, 0, 0.8)
    t = FakeTrainer(metrics())
    cb(t)
    assert t.stop is True


def test_early_stop_map5095_blocks_when_low():
    cb = make_early_stop(0.9, 0.9, 0, 0.8)
    t = FakeTrainer(metrics(m=0.79))
    cb(t)
    assert t.stop is False


def test_early_stop_precision_blocks_when_low():
    cb = make_early_stop(0.9, 0.9, 0, 0.8)
    t = FakeTrainer(metrics(p=0.89))
    cb(t)
    assert t.stop is False


def test_early_stop_zero_target_is_disabled():
    cb = make_early_stop(0, 0, 0, 0.8)
    t = FakeTrainer(metrics(p=0.1, r=0.1, m=0.8))
    cb(t)
    assert t.stop is True
    t2 = FakeTrainer(metrics(p=0.1, r=0.1, m=0.7))
    cb(t2)
    assert t2.stop is False


def test_early_stop_waits_min_epochs():
    cb = make_early_stop(0.5, 0.5, 10, 0)
    t = FakeTrainer(metrics(), epoch=3)
    cb(t)
    assert t.stop is False
    t2 = FakeTrainer(metrics(), epoch=9)
    cb(t2)
    assert t2.stop is True
