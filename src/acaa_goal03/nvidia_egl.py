"""Verify NVIDIA EGL devices against physical CUDA PCI addresses.

The CUDA driver query runs in a short-lived subprocess, before the policy
process initializes CUDA. No CUDA context or model is created by the query.
"""
from contextlib import contextmanager
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
import sys

from .openvla_bridge import canonical_pci

VENDOR_ENV = "__EGL_VENDOR_LIBRARY_FILENAMES"


def vendor_file():
    dirs = (Path("/usr/share/glvnd/egl_vendor.d"), Path("/etc/glvnd/egl_vendor.d"))
    files = {p.resolve() for directory in dirs if directory.is_dir()
             for p in directory.glob("*nvidia*.json") if p.is_file()}
    if len(files) != 1:
        raise RuntimeError("Exactly one NVIDIA EGL vendor configuration is required")
    return files.pop()


def checked_mapping(pairs):
    result, addresses = {}, set()
    for index, address in pairs:
        if type(index) is not int or index < 0 or index in result:
            raise ValueError("Invalid or duplicate EGL index")
        address = canonical_pci(address)
        if address in addresses:
            raise ValueError("Ambiguous EGL PCI address")
        result[index] = address
        addresses.add(address)
    if not result:
        raise RuntimeError("No NVIDIA EGL devices with verified PCI addresses")
    return result


def query_devices():
    """Read EGL_NV_device_cuda handles and resolve them with the CUDA driver."""
    egl = c.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [c.c_char_p]
    egl.eglGetProcAddress.restype = c.c_void_p

    def function(name, result, *arguments):
        address = egl.eglGetProcAddress(name.encode("ascii"))
        if not address:
            raise RuntimeError(name + " is unavailable")
        return c.CFUNCTYPE(result, *arguments)(address)

    devices = function("eglQueryDevicesEXT", c.c_uint, c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int))
    attribute = function("eglQueryDeviceAttribEXT", c.c_uint, c.c_void_p, c.c_int, c.POINTER(c.c_ssize_t))
    strings = function("eglQueryDeviceStringEXT", c.c_char_p, c.c_void_p, c.c_int)
    count = c.c_int()
    if not devices(0, None, c.byref(count)) or count.value <= 0:
        raise RuntimeError("EGL enumeration failed")
    handles = (c.c_void_p * count.value)()
    if not devices(count.value, handles, c.byref(count)):
        raise RuntimeError("EGL enumeration failed")
    cuda = c.CDLL("libcuda.so.1")
    cuda.cuInit.argtypes, cuda.cuInit.restype = [c.c_uint], c.c_int
    cuda.cuDeviceGetPCIBusId.argtypes = [c.c_char_p, c.c_int, c.c_int]
    cuda.cuDeviceGetPCIBusId.restype = c.c_int
    if cuda.cuInit(0) != 0:
        raise RuntimeError("CUDA driver initialization failed")
    pairs = []
    for index, device in enumerate(handles):
        extensions = strings(device, 0x3055) or b""
        if b"EGL_NV_device_cuda" not in extensions.split():
            continue
        handle = c.c_ssize_t()
        if not attribute(device, 0x323A, c.byref(handle)):
            raise RuntimeError("NVIDIA EGL CUDA attribute query failed")
        pci = c.create_string_buffer(32)
        if cuda.cuDeviceGetPCIBusId(pci, len(pci), int(handle.value)) != 0:
            raise RuntimeError("CUDA PCI address query failed")
        pairs.append((index, pci.value.decode("ascii")))
    return checked_mapping(pairs)


def isolated_mapping():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    source = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    output = subprocess.check_output([sys.executable, "-B", "-m", "acaa_goal03.nvidia_egl", "--query"],
                                     env=env, text=True, stderr=subprocess.PIPE)
    return checked_mapping(json.loads(output))


@contextmanager
def nvidia_mapping(bridge):
    """Install a per-process physical mapping while preserving the live GPU checks."""
    vendor = str(vendor_file())
    previous = os.environ.get(VENDOR_ENV)
    original = bridge.egl_pci_devices
    mapping = None

    def mapped_devices():
        nonlocal mapping
        if mapping is None:
            mapping = isolated_mapping()
        return dict(mapping)

    os.environ[VENDOR_ENV] = vendor
    bridge.egl_pci_devices = mapped_devices
    try:
        yield
    finally:
        bridge.egl_pci_devices = original
        if previous is None:
            os.environ.pop(VENDOR_ENV, None)
        else:
            os.environ[VENDOR_ENV] = previous


if __name__ == "__main__":
    if sys.argv[1:] != ["--query"]:
        raise SystemExit("Use --query")
    print(json.dumps(list(query_devices().items())))