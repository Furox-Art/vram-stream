"""CPU-only checks for prefetch_dataloader using a simulated CUDA runtime."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from vram_stream import dataloader, prefetch_dataloader


class FakeTensor:
    def __init__(self, value, device_type="cpu"):
        self.value = value
        self.device = SimpleNamespace(type=device_type)
        self.recorded = []

    def to(self, *, device, non_blocking):
        assert non_blocking is True
        return FakeTensor(self.value, device.type)

    def record_stream(self, stream):
        self.recorded.append(stream)


class FakeStream:
    def __init__(self):
        self.synchronized = 0
        self.waited = []

    def synchronize(self):
        self.synchronized += 1

    def wait_event(self, event):
        self.waited.append(event)


class FakeEvent:
    def __init__(self):
        self.recorded_on = None
        self.synchronized = 0

    def record(self, stream):
        self.recorded_on = stream

    def synchronize(self):
        self.synchronized += 1


class FakeCuda:
    def __init__(self):
        self.copy_stream = FakeStream()
        self.consumer = FakeStream()
        self.events = []
        self.selected = self.consumer

    def Stream(self, device=None):
        return self.copy_stream

    @contextmanager
    def stream(self, selected):
        previous = self.selected
        self.selected = selected
        try:
            yield
        finally:
            self.selected = previous

    def Event(self):
        event = FakeEvent()
        self.events.append(event)
        return event

    def current_stream(self, device):
        return self.consumer


class FakeTorch:
    def __init__(self):
        self.Tensor = FakeTensor
        self.cuda = FakeCuda()

    @staticmethod
    def device(name):
        assert name.startswith("cuda:")
        return SimpleNamespace(type="cuda", index=int(name.split(":", 1)[1]))


@pytest.fixture
def fake_torch(monkeypatch):
    fake = FakeTorch()
    monkeypatch.setattr(dataloader, "_cuda_device", lambda _: (fake, 0))
    return fake


def _rows():
    return [
        {"values": (FakeTensor([1, 2]), {"label": FakeTensor(0)}), "name": "row-0"},
        {"values": (FakeTensor([3, 4]), {"label": FakeTensor(1)}), "name": "row-1"},
        {"values": (FakeTensor([5, 6]), {"label": FakeTensor(2)}), "name": "row-2"},
    ]


def test_prefetch_dataloader_copies_nested_batches_in_order(fake_torch):
    source_rows = _rows()
    with prefetch_dataloader(iter(source_rows), device=1) as batches:
        received = list(batches)
    assert [batch["name"] for batch in received] == ["row-0", "row-1", "row-2"]
    for moved, original in zip(received, source_rows, strict=True):
        assert moved["values"][0].value == original["values"][0].value
        assert moved["values"][0].device.type == "cuda"
        assert moved["values"][1]["label"].device.type == "cuda"
        assert moved["values"][0].recorded == [fake_torch.cuda.consumer]
    assert len(fake_torch.cuda.events) == 3
    assert all(
        event.recorded_on is fake_torch.cuda.copy_stream
        for event in fake_torch.cuda.events
    )
    assert all(event.synchronized == 1 for event in fake_torch.cuda.events)
    assert fake_torch.cuda.copy_stream.synchronized == 1
    assert fake_torch.cuda.consumer.waited == fake_torch.cuda.events


def test_prefetch_dataloader_drains_copies_on_early_exit(fake_torch):
    with prefetch_dataloader(iter(_rows())) as batches:
        first = next(batches)
        assert first["name"] == "row-0"
    assert fake_torch.cuda.copy_stream.synchronized == 1
    assert fake_torch.cuda.events[0].synchronized == 1


def test_prefetch_dataloader_rejects_tensors_already_on_device(fake_torch):
    loader = iter([{"values": (FakeTensor([1], device_type="cuda"),)}])
    with prefetch_dataloader(loader) as batches:
        with pytest.raises(ValueError, match="CPU input tensors"):
            next(batches)
    assert fake_torch.cuda.copy_stream.synchronized == 2
    assert fake_torch.cuda.events == []
