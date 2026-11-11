"""Enumerate Vulkan UUIDs without creating a logical device or command queue.

Definitions follow Khronos Vulkan-Headers vulkan_core.h and Vulkan 1.1 ID
properties. This is discovery, not a renderer, and must run in a Slurm job.
"""
import ctypes as C
import uuid


class ApplicationInfo(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p),
                ("pApplicationName", C.c_char_p), ("applicationVersion", C.c_uint32),
                ("pEngineName", C.c_char_p), ("engineVersion", C.c_uint32),
                ("apiVersion", C.c_uint32)]


class InstanceCreateInfo(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p), ("flags", C.c_uint32),
                ("pApplicationInfo", C.POINTER(ApplicationInfo)),
                ("enabledLayerCount", C.c_uint32), ("ppEnabledLayerNames", C.c_void_p),
                ("enabledExtensionCount", C.c_uint32), ("ppEnabledExtensionNames", C.c_void_p)]


class IDProperties(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p),
                ("deviceUUID", C.c_ubyte * 16), ("driverUUID", C.c_ubyte * 16),
                ("deviceLUID", C.c_ubyte * 8), ("deviceNodeMask", C.c_uint32),
                ("deviceLUIDValid", C.c_uint32)]


class PCIProperties(C.Structure):
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p),
                ("pciDomain", C.c_uint32), ("pciBus", C.c_uint32),
                ("pciDevice", C.c_uint32), ("pciFunction", C.c_uint32)]


class Properties2(C.Structure):
    # VkPhysicalDeviceProperties is an output-only, <=2048-byte blob on this
    # 64-bit ABI. Explicit uint64 alignment preserves its native alignment.
    _fields_ = [("sType", C.c_uint32), ("pNext", C.c_void_p),
                ("properties", C.c_uint64 * 256)]


def enumerate_vulkan_devices():
    if C.sizeof(C.c_void_p) != 8:
        raise RuntimeError("Probe requires the cluster's 64-bit ABI")
    lib = C.CDLL("libvulkan.so.1")
    create = lib.vkCreateInstance
    create.argtypes = [C.POINTER(InstanceCreateInfo), C.c_void_p, C.POINTER(C.c_void_p)]
    create.restype = C.c_int32
    enumerate_devices = lib.vkEnumeratePhysicalDevices
    enumerate_devices.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p)]
    enumerate_devices.restype = C.c_int32
    get_properties = lib.vkGetPhysicalDeviceProperties2
    get_properties.argtypes = [C.c_void_p, C.POINTER(Properties2)]
    get_properties.restype = None
    destroy = lib.vkDestroyInstance
    destroy.argtypes = [C.c_void_p, C.c_void_p]
    destroy.restype = None
    app = ApplicationInfo(sType=0, pApplicationName=b"b601-enumeration",
                          apiVersion=(1 << 22) | (1 << 12))
    info = InstanceCreateInfo(sType=1, pApplicationInfo=C.pointer(app))
    instance = C.c_void_p()
    result = create(C.byref(info), None, C.byref(instance))
    if result != 0:
        raise RuntimeError("vkCreateInstance returned VkResult %d" % result)
    try:
        count = C.c_uint32()
        result = enumerate_devices(instance, C.byref(count), None)
        if result != 0 or not 0 < count.value <= 32:
            raise RuntimeError("Cannot enumerate Vulkan physical devices: %d" % result)
        handles = (C.c_void_p * count.value)()
        result = enumerate_devices(instance, C.byref(count), handles)
        if result != 0:
            raise RuntimeError("Vulkan physical device list changed: %d" % result)
        rows = []
        for index in range(count.value):
            pci = PCIProperties(sType=1000212000)
            ids = IDProperties(sType=1000071004, pNext=C.cast(C.pointer(pci), C.c_void_p))
            props = Properties2(sType=1000059001, pNext=C.cast(C.pointer(ids), C.c_void_p))
            get_properties(handles[index], C.byref(props))
            raw = C.string_at(C.addressof(props.properties), C.sizeof(props.properties))
            header = (C.c_uint32 * 5).from_buffer_copy(raw[:20])
            rows.append({"vulkan_index": index,
                         "name": raw[20:276].split(b"\0", 1)[0].decode("utf-8", "replace"),
                         "vendor_id": header[2], "device_id": header[3],
                         "uuid": "GPU-" + str(uuid.UUID(bytes=bytes(ids.deviceUUID))),
                         "pci_bus_id": "%08X:%02X:%02X.%d" % (
                             pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction)})
        return rows
    finally:
        destroy(instance, None)


def allocated_gpu(rows, scheduler):
    """Use scheduler ownership, never a hardcoded or lowest-utilization card."""
    spec = scheduler.get("SLURM_JOB_GPUS") or scheduler.get("SLURM_STEP_GPUS")
    if not spec:
        raise ValueError("Slurm GPU ownership is missing")
    tokens = [v.strip() for v in spec.split(",") if v.strip()]
    if len(tokens) != 1:
        raise ValueError("Exactly one allocated GPU is required")
    token = tokens[0]
    matches = [row for row in rows if token in (row["index"], row["uuid"])]
    if len(matches) != 1:
        raise ValueError("Slurm GPU does not map uniquely to nvidia-smi")
    return matches[0]


def renderer_index(vulkan_rows, gpu_uuid):
    matches = [row for row in vulkan_rows if row["uuid"].lower() == gpu_uuid.lower()]
    if len(matches) != 1:
        raise ValueError("Allocated GPU does not map uniquely to Vulkan UUID")
    return matches[0]["vulkan_index"]
