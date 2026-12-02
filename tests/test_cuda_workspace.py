import ctypes as ct
import json
import sys

import pytest

from vram_stream import cli, cuda_workspace, verify_cuda_workspace


def _set_pointer(output, pointer_type, value):
    ct.cast(output, ct.POINTER(pointer_type)).contents.value = value


class SimulatedDriver:
    """Exercise CUDA call ordering and distinct CPU and GPU RAM addresses."""

    ram_device_address = 2**48

    def __init__(self):
        self.calls = []
        self.failure = None
        self.can_map = 1
        self.write_results = True

    def call(self, name, *args):
        self.calls.append(name)
        if name == self.failure:
            raise cuda_workspace.CudaWorkspaceError(f"simulated {name} failure")
        handler = getattr(self, name, None)
        if handler:
            handler(*args)

    def cuDeviceGet(self, output, ordinal):
        _set_pointer(output, ct.c_int, ordinal)

    def cuDeviceGetAttribute(self, output, attribute, device):
        assert attribute == 19
        _set_pointer(output, ct.c_int, self.can_map)

    def cuDevicePrimaryCtxRetain(self, output, device):
        _set_pointer(output, ct.c_void_p, 1)

    def cuMemAlloc_v2(self, output, size):
        self.vram = ct.create_string_buffer(size)
        _set_pointer(output, ct.c_uint64, ct.addressof(self.vram))

    def cuMemHostAlloc(self, output, size, flags):
        assert flags == 0x02
        self.ram = ct.create_string_buffer(size)
        _set_pointer(output, ct.c_void_p, ct.addressof(self.ram))

    def cuMemHostGetDevicePointer_v2(self, output, host, flags):
        assert host.value == ct.addressof(self.ram)
        assert flags == 0
        _set_pointer(output, ct.c_uint64, self.ram_device_address)

    def cuModuleLoadData(self, output, ptx):
        assert b".visible .entry verify_memory(" in ptx
        _set_pointer(output, ct.c_void_p, 2)

    def cuModuleGetFunction(self, output, module, name):
        assert name == b"verify_memory"
        _set_pointer(output, ct.c_void_p, 3)

    def cuMemsetD32_v2(self, device_pointer, value, count):
        assert count == 1
        ct.c_uint32.from_address(device_pointer).value = value

    def cuLaunchKernel(
        self, function, gx, gy, gz, bx, by, bz, shared, stream, params, extra
    ):
        assert (gx, gy, gz, by, bz, shared) == (1, 1, 1, 1, 1, 0)
        if self.write_results:
            pointers = [ct.c_uint64.from_address(address).value for address in params]
            for lane in range(bx):
                ram_address = (
                    ct.addressof(self.ram)
                    + pointers[2 * lane + 1]
                    - self.ram_device_address
                )
                host = ct.c_uint32.from_address(ram_address)
                device = ct.c_uint32.from_address(pointers[2 * lane])
                host.value, device.value = (
                    host.value + device.value,
                    host.value ^ device.value,
                )

    def cuMemcpyDtoH_v2(self, output, device_pointer, size):
        ct.memmove(output, device_pointer, size)


@pytest.fixture
def driver(monkeypatch):
    simulated = SimulatedDriver()
    monkeypatch.setattr(cuda_workspace, "_CudaDriver", lambda: simulated)
    return simulated


def test_workspace_uses_two_addressable_regions(driver):
    with cuda_workspace.open_cuda_workspace(
        vram_bytes=40, ram_bytes=61, device=2
    ) as memory:
        assert memory.device == 2
        assert memory.gpu_accessible_bytes == 101
        assert memory.vram_device_pointer == ct.addressof(driver.vram)
        assert memory.ram_host_pointer == ct.addressof(driver.ram)
        assert memory.ram_device_pointer == driver.ram_device_address
    assert driver.calls[-5:] == [
        "cuCtxSynchronize",
        "cuMemFreeHost",
        "cuMemFree_v2",
        "cuCtxPopCurrent_v2",
        "cuDevicePrimaryCtxRelease_v2",
    ]


def test_mapping_failure_releases_both_allocations(driver):
    driver.failure = "cuMemHostGetDevicePointer_v2"
    with (
        pytest.raises(cuda_workspace.CudaWorkspaceError, match="simulated"),
        cuda_workspace.open_cuda_workspace(vram_bytes=16, ram_bytes=16),
    ):
        pytest.fail("mapping failed before either pointer could be used")
    assert driver.calls[-4:] == [
        "cuMemFreeHost",
        "cuMemFree_v2",
        "cuCtxPopCurrent_v2",
        "cuDevicePrimaryCtxRelease_v2",
    ]


def test_device_without_mapping_is_rejected_before_allocating(driver):
    driver.can_map = 0
    with (
        pytest.raises(cuda_workspace.CudaWorkspaceError, match="mapped host memory"),
        cuda_workspace.open_cuda_workspace(vram_bytes=16, ram_bytes=16),
    ):
        pytest.fail("the device cannot map RAM")
    assert driver.calls[-1] == "cuDeviceGetAttribute"


def test_zero_ram_budget_is_rejected_before_cuda(driver):
    with (
        pytest.raises(ValueError, match="ram_bytes"),
        cuda_workspace.open_cuda_workspace(vram_bytes=16, ram_bytes=0),
    ):
        pytest.fail("the RAM budget is invalid")
    assert driver.calls == []


def test_memory_command_verifies_writes_to_both_regions(driver, capsys):
    assert (
        cli.main(["memory", "--vram-mib", "1", "--ram-mib", "2", "--device", "2"]) == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "device": "cuda:2",
        "vram_bytes": 2**20,
        "mapped_ram_bytes": 2 * 2**20,
        "gpu_accessible_bytes": 3 * 2**20,
        "words_verified_per_region": 2,
        "verified": True,
    }
    assert driver.calls.count("cuLaunchKernel") == 1
    assert driver.calls.count("cuMemcpyDtoH_v2") == 2


def test_public_verify_entry_point_matches_cli(driver):
    report = verify_cuda_workspace(vram_bytes=64, ram_bytes=64, device=0)
    assert report["verified"] is True
    assert report["words_verified_per_region"] == 2
    assert report["device"] == "cuda:0"


def test_probe_rejects_unchanged_words(driver):
    driver.write_results = False
    with pytest.raises(cuda_workspace.CudaWorkspaceError, match="did not match"):
        cuda_workspace.verify_cuda_workspace(vram_bytes=31, ram_bytes=40)
    assert "cuModuleUnload" in driver.calls
    assert "cuMemFreeHost" in driver.calls


def test_zero_bound_is_rejected_for_device_index(driver):
    with (
        pytest.raises(ValueError, match="device must be at most"),
        cuda_workspace.open_cuda_workspace(vram_bytes=8, ram_bytes=8, device=2**31),
    ):
        pytest.fail("the device index exceeds the CUDA driver range")
    assert driver.calls == []


def test_verification_checks_one_word_for_tiny_regions(driver):
    report = verify_cuda_workspace(vram_bytes=4, ram_bytes=7, device=1)
    assert report["words_verified_per_region"] == 1
    assert report["gpu_accessible_bytes"] == 11
    assert driver.calls.count("cuLaunchKernel") == 1


class _LoadedFunction:
    def __init__(self):
        self.argtypes = None
        self.restype = None
        self.calls = []

    def __call__(self, *arguments):
        self.calls.append(arguments)
        return 0


class _LoadedLibrary:
    def __init__(self, missing=()):
        self.functions = {}
        self.missing = set(missing)

    def __getattr__(self, name):
        if name in self.missing:
            raise AttributeError(name)
        function = _LoadedFunction()
        self.functions[name] = function
        return function


def test_driver_loads_linux_library(monkeypatch):
    library = _LoadedLibrary()
    loaded = []

    def cdll(name):
        loaded.append(name)
        return library

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ct, "CDLL", cdll)
    driver = cuda_workspace._CudaDriver()
    assert loaded == ["libcuda.so.1"]
    for name, arguments in cuda_workspace._CUDA_ARGUMENTS.items():
        assert driver._calls[name].argtypes == arguments
        assert driver._calls[name].restype is ct.c_int
    assert driver.call("cuInit", 0) is None


def test_driver_loads_windows_library(monkeypatch):
    library = _LoadedLibrary()
    loaded = []

    def windll(name):
        loaded.append(name)
        return library

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ct, "WinDLL", windll, raising=False)
    driver = cuda_workspace._CudaDriver()
    assert loaded == ["nvcuda.dll"]
    assert len(driver._calls) == len(cuda_workspace._CUDA_ARGUMENTS)


def test_driver_rejects_unsupported_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(cuda_workspace.CudaWorkspaceError, match="Linux and Windows"):
        cuda_workspace._CudaDriver()


def test_driver_reports_a_missing_library(monkeypatch):
    def broken(_):
        raise OSError("the driver is not installed")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ct, "CDLL", broken)
    with pytest.raises(
        cuda_workspace.CudaWorkspaceError, match="could not be loaded"
    ):
        cuda_workspace._CudaDriver()


def test_driver_reports_a_missing_entry_point(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ct, "CDLL", lambda _: _LoadedLibrary(missing={"cuInit"}))
    with pytest.raises(cuda_workspace.CudaWorkspaceError, match="missing cuInit"):
        cuda_workspace._CudaDriver()


def test_driver_rejects_a_32_bit_process(monkeypatch):
    class SmallPointers:
        @staticmethod
        def sizeof(_):
            return 4

    monkeypatch.setattr(cuda_workspace, "ct", SmallPointers())
    with pytest.raises(cuda_workspace.CudaWorkspaceError, match="64-bit"):
        cuda_workspace._CudaDriver()


def _driver_with_calls(**calls):
    driver = object.__new__(cuda_workspace._CudaDriver)
    driver._calls = calls
    return driver


def test_driver_call_reports_the_driver_error_text():
    def get_error_string(status, message):
        message._obj.value = b"driver exploded"

    driver = _driver_with_calls(
        pulse=lambda *_: 3, cuGetErrorString=get_error_string
    )
    with pytest.raises(
        cuda_workspace.CudaWorkspaceError,
        match=r"pulse failed \(3\): driver exploded",
    ):
        driver.call("pulse")


def test_driver_call_maps_oom_status_and_unknown_text():
    def get_error_string(status, message):
        message._obj.value = None

    driver = _driver_with_calls(
        allocate=lambda *_: 2, cuGetErrorString=get_error_string
    )
    with pytest.raises(cuda_workspace.CudaOutOfMemoryError, match="unknown CUDA error"):
        driver.call("allocate")

