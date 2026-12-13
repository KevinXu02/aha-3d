"""Explicit CPU or uniquely bound NVIDIA/Vulkan Workbench execution."""
from contextlib import ExitStack, contextmanager
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import NamedTuple
from .engine.budget import BudgetStop
from .io import file_record, signature, write
from .owned_process import cancel_event
from .runtime import gpu_choices, gpu_env, require_gpu, workbench_slot
from .video_input.geometry_review import process


_DEVICE_SELECTOR = r'[0-9a-fA-F]{4}/[0-9a-fA-F]{4}/[0-9a-fA-F]+'
_BINDING_CACHE_VERSION = 2


class _NvmlDevice(NamedTuple):
    uuid: str
    bus: str
    pci: str
    name: str
    index: int
    compute_mode: str

    @property
    def model(self):
        value = int(self.pci, 16)
        return f'{value & 0xffff:04x}/{value >> 16:04x}'


def _nvml_rows(nvml_text):
    rows = []
    for fields in csv.reader(nvml_text.splitlines(), skipinitialspace=True):
        if not fields:
            continue
        if len(fields) != 6:
            raise ValueError('Expected six columns in the NVML GPU listing, including compute_mode')
        uuid, bus, pci, name, index, compute_mode = (value.strip() for value in fields)
        if not compute_mode:
            raise ValueError('Missing compute_mode in the NVML GPU listing')
        rows.append(_NvmlDevice(uuid, bus, pci, name, int(index), compute_mode))
    return rows


def _matches_allocation(allocation, index, uuid):
    allocation = allocation.strip()
    if allocation.isdigit():
        return allocation == str(index)
    return allocation.casefold() == uuid.casefold()


def _select_nvml(rows, allocation, target_index):
    if allocation:
        matches = [row for row in rows if _matches_allocation(allocation, row.index, row.uuid)]
        if len(matches) != 1:
            raise ValueError(f'Allocated GPU {allocation!r} does not match a unique NVML device index or UUID')
        return matches[0]
    if target_index is not None:
        matches = [row for row in rows if row.index == target_index]
        if len(matches) != 1:
            raise ValueError(f'GPU index {target_index} does not match a unique NVML device')
        return matches[0]
    if len(rows) != 1:
        raise ValueError('Workbench GPU requires exactly one visible NVIDIA GPU when no target is specified')
    return rows[0]


def _blender_devices(vulkan_text, target):
    model = target.model
    if (not target.uuid.casefold().startswith('gpu-') or not target.bus
            or not model.startswith('10de/') or 'NVIDIA' not in target.name.upper()):
        raise ValueError('Incomplete or non-NVIDIA NVML identity')
    pci_devices = []
    named_devices = []
    for line in vulkan_text.splitlines():
        if 'NVIDIA' not in line.upper():
            continue
        match = re.search(rf'\b{_DEVICE_SELECTOR}\b', line)
        if match:
            device = match.group()
            if device.rsplit('/', 1)[0].lower() == model:
                pci_devices.append(device)
        else:
            match = re.match(r'^\s*(\d+)\s*[:.)]\s*(.+?)\s*$', line)
            if not match:
                raise ValueError('Unrecognized NVIDIA Vulkan device listing')
            if match.group(2).casefold() == target.name.casefold():
                named_devices.append(match.group(1))

    devices = pci_devices or named_devices
    if not devices:
        raise ValueError(f'No Vulkan NVIDIA device matches NVML GPU {target.index} ({target.name})')
    if (pci_devices and named_devices) or len({device.lower() for device in devices}) != len(devices):
        raise ValueError(f'Ambiguous Vulkan NVIDIA device listing for NVML GPU {target.index}')
    return devices


def _vulkan_peers(vulkaninfo_text, model):
    """Read physical identities in Vulkan enumeration order for one PCI model."""
    vendor, product = (int(part, 16) for part in model.split('/'))
    peers = []
    for block in re.split(r'(?m)^[ \t]*GPU\d+:[ \t]*$', vulkaninfo_text)[1:]:
        props = dict(re.findall(
            r'(?m)^[ \t]*(vendorID|deviceID|deviceUUID|pciDomain|pciBus|pciDevice|pciFunction)[ \t]*=[ \t]*(\S+)',
            block))
        try:
            ids = (int(props.get('vendorID', '0'), 0), int(props.get('deviceID', '0'), 0))
        except ValueError as error:
            raise ValueError('vulkaninfo reported an invalid vendorID or deviceID while identifying NVIDIA peers') from error
        if ids != (vendor, product):
            continue
        try:
            domain, bus, device, function = (int(props[key], 0)
                for key in ('pciDomain', 'pciBus', 'pciDevice', 'pciFunction'))
            pci_bus = f'{domain:08x}:{bus:02x}:{device:02x}.{function}'
        except (KeyError, ValueError):
            pci_bus = None
        peers.append((props.get('deviceUUID'), pci_bus))
    return peers


def _bind_nvidia(devices, rows, target, allocation, vulkaninfo_text):
    model = target.model
    device = devices[0]
    pci_ids = '/' in device
    vulkan_uuid = vulkan_pci_bus = None
    rule = 'Unique Vulkan device matched by PCI model or full name'
    if len(devices) > 1:
        if not vulkaninfo_text:
            raise ValueError(f'vulkaninfo is required to identify ambiguous NVIDIA peers for NVML GPU {target.index}')
        peers = _vulkan_peers(vulkaninfo_text, model)
        if len(peers) != len(devices):
            raise ValueError(f'vulkaninfo and Blender NVIDIA device counts differ for {model}')
        target_uuid = target.uuid.casefold().removeprefix('gpu-')
        matches = [(ordinal, uuid, bus) for ordinal, (uuid, bus) in enumerate(peers)
                   if uuid and uuid.casefold() == target_uuid and bus == target.bus.casefold()]
        if len(matches) != 1:
            raise ValueError(f'vulkaninfo did not uniquely match UUID and PCI bus for NVML GPU {target.index} '
                             f'({target.uuid}, {target.bus}) among ambiguous NVIDIA peers')
        ordinal, vulkan_uuid, vulkan_pci_bus = matches[0]
        if pci_ids:
            matched = [d for d in devices if int(d.rsplit('/', 1)[1], 16) == ordinal]
            if len(matched) != 1:
                raise ValueError(f'Vulkan NVIDIA device ordinal {ordinal} did not uniquely match a Blender selector '
                                 f'for NVML GPU {target.index}')
            device = matched[0]
        else:
            device = sorted(devices, key=int)[ordinal]
        rule = 'Vulkan UUID and PCI bus matched to NVML, then mapped by PCI model ordinal'
    else:
        peers = [row for row in rows if (row.model == model if pci_ids
                 else row.name.casefold() == target.name.casefold())]
        if len(peers) != 1:
            raise ValueError(f'NVML and Vulkan NVIDIA device counts differ for GPU {target.index} ({target.name})')
    return dict(backend='vulkan', device=device, no_fallback=True, nvml_uuid=target.uuid,
        nvml_bus=target.bus, nvml_pci=target.pci, nvml_name=target.name, nvml_index=str(target.index),
        vulkan_uuid=vulkan_uuid, vulkan_pci_bus=vulkan_pci_bus,
        multi_gpu=len(rows) > 1, compute_mode=target.compute_mode, allocation=allocation or None, binding_rule=rule)


def select_nvidia(vulkan_text, nvml_text, allocation='', *, target_index=None, vulkaninfo_text=None):
    rows = _nvml_rows(nvml_text)
    target = _select_nvml(rows, allocation, target_index)
    return _bind_nvidia(_blender_devices(vulkan_text, target), rows, target, allocation, vulkaninfo_text)


def workbench_blender(runtime):
    """Resolve the Workbench Blender binary, falling back to runtime.blender."""
    return runtime.get('workbench_blender') or runtime.get('blender')


def _wrapped(command):
    return [sys.executable, '-m', 'aha3d.xvfb_guard', *command]


def _private_cache_directory(path):
    try:
        path.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                return None
        finally:
            os.close(fd)
    except OSError:
        return None
    return True


def _cache_root():
    root = Path(f'/var/tmp/aha3d-workbench-cache-{os.getuid()}')
    return root if _private_cache_directory(root) else None


def _shader_paths(cache_dir, evidence, gpu, lease):
    folders = {'XDG_CACHE_HOME': 'xdg', '__GL_SHADER_DISK_CACHE_PATH': 'shader'}
    if cache_dir is not None:
        root = cache_dir / f'shader_cache_gpu{gpu}'
        if _private_cache_directory(root) and all(_private_cache_directory(root / name) for name in folders.values()):
            return {key: str(root / name) for key, name in folders.items()}
    root = Path(lease.enter_context(tempfile.TemporaryDirectory(prefix='aha3d-shader-', dir=evidence)))
    for name in folders.values():
        (root / name).mkdir(mode=0o700)
    return {key: str(root / name) for key, name in folders.items()}


@contextmanager
def _binding_cache_lock(directory, cancel=None):
    try:
        fd = os.open(directory / 'workbench_binding.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError:
        yield False
        return
    try:
        deadline = time.monotonic() + 2.0
        while True:
            if cancel is not None and cancel.is_set():
                raise TimeoutError('Workbench binding cache lock cancelled')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                delay = min(0.05, deadline - time.monotonic())
                if delay <= 0:
                    break
                if cancel is None:
                    time.sleep(delay)
                else:
                    cancel.wait(delay)
            except OSError:
                break
            else:
                yield True
                return
    finally:
        os.close(fd)
    yield False


def _read_binding_cache(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ValueError('Workbench binding cache entry is not private')
        return json.load(stream)


def _evict_binding_cache(cache_path, expected_entry):
    try:
        with _binding_cache_lock(cache_path.parent) as acquired:
            if not acquired:
                return False
            try:
                current = _read_binding_cache(cache_path)
            except FileNotFoundError:
                return True
            except (ValueError, OSError):
                return False
            if current == expected_entry:
                cache_path.unlink(missing_ok=True)
    except OSError:
        return False
    return True


def _boot_id():
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except (ValueError, OSError):
        return ''


def _probe_nvml(log, *, timeout, env):
    # NVML sees physical devices independently of CUDA_VISIBLE_DEVICES.
    process(['nvidia-smi',
             '--query-gpu=uuid,pci.bus_id,pci.device_id,name,index,compute_mode', '--format=csv,noheader'],
            log, timeout=min(timeout, 30), env=env)
    return _nvml_rows(log.read_text())


def _nvml_device_table(devices):
    return sorted([int(index), uuid.strip().casefold()] for index, uuid in devices)


def _probe_nvml_table(log, *, timeout, env):
    process(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
            log, timeout=min(timeout, 10), env=env)
    return _nvml_device_table(csv.reader(log.read_text().splitlines(), skipinitialspace=True))


_CUDA_VISIBLE_UUIDS_SCRIPT = """
import ctypes
import uuid

cuda = ctypes.CDLL('libcuda.so.1')

def check(function, *args):
    result = function(*args)
    if result:
        raise RuntimeError(f'{function.__name__} failed with CUDA error {result}')

# Enumerate devices without creating a context, including in Exclusive_Process mode.
check(cuda.cuInit, 0)
count = ctypes.c_int()
check(cuda.cuDeviceGetCount, ctypes.byref(count))
for ordinal in range(count.value):
    device = ctypes.c_int()
    device_uuid = (ctypes.c_ubyte * 16)()
    check(cuda.cuDeviceGet, ctypes.byref(device), ordinal)
    check(cuda.cuDeviceGetUuid, ctypes.byref(device_uuid), device)
    print(f'GPU-{uuid.UUID(bytes=bytes(device_uuid))}')
"""


def _probe_cuda_uuids(cuda_log, *, timeout, env):
    try:
        process([sys.executable, '-c', _CUDA_VISIBLE_UUIDS_SCRIPT], cuda_log,
                timeout=min(timeout, 10), env=env)
        return {line.strip().casefold() for line in cuda_log.read_text().splitlines()}
    except BudgetStop:
        raise
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        raise ValueError(f'CUDA failed to resolve CUDA_VISIBLE_DEVICES. See {cuda_log}') from error


def _visible_workbench_gpus(requested, log, *, timeout, env):
    mask = env.get('CUDA_VISIBLE_DEVICES')
    gpus = requested
    allowed = {}
    if mask is not None:
        rows = _probe_nvml(log, timeout=timeout, env=env)
        for token in mask.split(','):
            token = token.strip().casefold()
            if not token.isdecimal():
                # CUDA stops reading the mask at an invalid device identifier.
                if not token.startswith('gpu-') or len(token) == 4:
                    break
                matches = [row for row in rows if row.uuid.casefold().startswith(token)]
                if len(matches) != 1:
                    break
                row = matches[0]
                if row.index not in allowed:
                    allowed[row.index] = row.uuid.casefold()
                    continue
            # Let CUDA resolve numeric ordinals and repeated UUIDs.
            visible = _probe_cuda_uuids(log.with_name('cuda_visibility.log'), timeout=timeout, env=env)
            allowed = {row.index: row.uuid.casefold() for row in rows if row.uuid.casefold() in visible}
            break
        gpus = [gpu for gpu in requested if gpu in allowed]
    if not gpus:
        raise ValueError(f'GPU Workbench has no runtime GPU in CUDA_VISIBLE_DEVICES (runtime choices {requested})')
    return gpus, allowed


def _reusable_selector(device):
    return isinstance(device, str) and re.fullmatch(_DEVICE_SELECTOR, device) is not None


def _vulkan_peer_matches(binding, log, *, timeout, env):
    """Return None if Vulkan enumeration is unavailable, otherwise test the selector."""
    try:
        process(['vulkaninfo'], log, timeout=min(timeout, 30), env=env)
        info = log.read_text()
    except BudgetStop:
        raise
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    try:
        model, ordinal = binding['device'].rsplit('/', 1)
        ordinal = int(ordinal, 16)
        peers = _vulkan_peers(info, model.lower())
    except ValueError:
        return False
    uuid = binding['nvml_uuid'].casefold().removeprefix('gpu-')
    return 0 <= ordinal < len(peers) and (peers[ordinal][0] or '').casefold() == uuid


def _cached_binding(cache_path, cache_key, binary, gpu, probe_dir, *, timeout, env, launch_env, cancel,
                    rejected_entries=()):
    with _binding_cache_lock(cache_path.parent, cancel) as acquired:
        if not acquired:
            return None, None, False
        try:
            cached = _read_binding_cache(cache_path)
        except (FileNotFoundError, ValueError):
            return None, None, True
        except OSError:
            return None, None, False
    if (not isinstance(cached, dict) or cached.get('cache_key') != cache_key
            or (rejected_entries and signature(cached) in rejected_entries)):
        _evict_binding_cache(cache_path, cached)
        return None, None, True
    binding = cached.get('binding')
    if (not isinstance(binding, dict) or binding.get('admitted_cuda_index') != gpu
            or binding.get('binary') != str(binary) or not _reusable_selector(binding.get('device'))
            or not isinstance(binding.get('multi_gpu'), bool) or 'vulkan_uuid' not in binding):
        _evict_binding_cache(cache_path, cached)
        return None, None, True
    log = probe_dir / 'nvml_cache_check.log'
    try:
        observed = _probe_nvml_table(log, timeout=timeout, env=env)
    except BudgetStop:
        raise
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired):
        return None, None, True
    uuid = binding.get('nvml_uuid')
    multi_gpu = len(observed) > 1
    vulkan_uuid = binding.get('vulkan_uuid')
    if (observed == cached.get('nvml_devices') and isinstance(uuid, str)
            and [gpu, uuid.casefold()] in observed
            and binding['multi_gpu'] == multi_gpu
            and (vulkan_uuid is None or (isinstance(vulkan_uuid, str) and bool(vulkan_uuid.strip())))
            and (not cache_key['allocation'] or _matches_allocation(cache_key['allocation'], gpu, uuid))):
        if vulkan_uuid is None:
            return binding, (cache_path, cached), True
        matches = _vulkan_peer_matches(binding, probe_dir / 'vulkaninfo_cache_check.log', timeout=timeout,
                                       env=dict(launch_env, CUDA_VISIBLE_DEVICES=uuid))
        if matches is None:
            return None, None, True
        if matches:
            return binding, (cache_path, cached), True
    _evict_binding_cache(cache_path, cached)
    return None, None, True


def _session_lock(session):
    # Sessions stay in memory. Receipts serialize only the binding's dictionary fields.
    return session.setdefault('_session_lock', threading.Lock())


@contextmanager
def _locked_session(session, cancel):
    if session is None:
        yield
        return
    lock = _session_lock(session)
    while True:
        if cancel is not None and cancel.is_set():
            raise TimeoutError('GPU lease acquisition cancelled')
        if lock.acquire(timeout=0.1):
            break
    try:
        yield
    finally:
        lock.release()


def _pinned_gpu(binding, pin, gpus, binary, allocation):
    if pin is None:
        if binding is None:
            return None
        pin = binding['admitted_cuda_index'], binding['nvml_uuid'], binding['binary'], binding.get('allocation')
    gpu, uuid, pinned_binary, pinned_allocation = pin
    if (gpu not in gpus or pinned_binary != str(binary)
            or bool(allocation) != bool(pinned_allocation)
            or (allocation and not _matches_allocation(allocation, gpu, uuid))):
        raise ValueError('Workbench GPU admission changed within one diagnostic call')
    return gpu


def _clear_session_binding(session):
    session.pop('binding', None)
    if not session.get('_active_calls', 0):
        session.pop('_pinned_gpu', None)


@contextmanager
def _active_session_pin(session, gpu, uuid, binary, allocation):
    # Enter with the session lock held. Blender runs after the lock is released.
    session['_pinned_gpu'] = gpu, uuid.casefold(), str(binary), allocation
    session['_active_calls'] = session.get('_active_calls', 0) + 1
    try:
        yield
    finally:
        with _locked_session(session, cancel=None):
            session['_active_calls'] -= 1
            if not session['_active_calls'] and session.get('binding') is None:
                session.pop('_pinned_gpu', None)


def _invalidate_binding_unlocked(session, expected, cache_info):
    # Keep retries from reloading the failed cache entry as the session is cleared.
    if cache_info is not None:
        if session is not None:
            session.setdefault('_rejected_cache_entries', set()).add(signature(cache_info[1]))
        _evict_binding_cache(*cache_info)
    if session is not None and session.get('binding') is expected:
        _clear_session_binding(session)


def _invalidate_binding(session, expected, cache_info):
    with _locked_session(session, cancel=None):
        _invalidate_binding_unlocked(session, expected, cache_info)


class _Binding(dict):
    """JSON evidence with eviction context kept in instance attributes."""
    def __init__(self, binding, *, nvml_devices, cache, session, session_binding=None):
        super().__init__(binding)
        self._nvml_devices = nvml_devices
        self._binding_cache = cache
        self._workbench_session = session
        if session_binding is not None:
            self._session_binding = session_binding


def _probe_binding(binary, probe_dir, rows, target, allocation, *, timeout, env):
    listing = probe_dir / 'vulkan_devices.log'
    process(_wrapped([str(binary), '--gpu-backend', 'vulkan', '--gpu-device', 'help', '-b']),
            listing, timeout=min(timeout, 90), env=env)
    devices = _blender_devices(listing.read_text(), target)
    vulkaninfo_text = None
    if len(devices) > 1:
        info = probe_dir / 'vulkaninfo.log'
        try:
            process(['vulkaninfo'], info, timeout=min(timeout, 30), env=env)
            vulkaninfo_text = info.read_text()
        except BudgetStop:
            raise
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            raise ValueError(f'vulkaninfo failed to identify ambiguous NVIDIA peers for NVML GPU {target.index}. '
                             f'See {info}') from error
    binding = _bind_nvidia(devices, rows, target, allocation, vulkaninfo_text)
    binding.update(admitted_cuda_index=target.index, binary=str(binary))
    return binding


def run(config, command, log, *, env, on_admitted=None, on_yield=None):
    """Run Workbench, calling on_admitted(gpu, compute_mode) before launching the worker."""
    device=config.get('workbench_device','cpu')
    if device not in ('cpu','gpu'):raise ValueError('workbench_device must be cpu or gpu')
    env=dict(env);log=Path(log);timeout=config.get('blender_timeout',2400)
    if device=='cpu':
        env.update(CUDA_VISIBLE_DEVICES='',LIBGL_ALWAYS_SOFTWARE='1',__GLX_VENDOR_LIBRARY_NAME='mesa')
        driver=config.get('scope_software_gl_dri')
        if driver:
            if not (Path(driver)/'swrast_dri.so').is_file():raise ValueError('Configured software GL driver is missing')
            env['LIBGL_DRIVERS_PATH']=str(driver)
        if on_admitted is not None:
            on_admitted(None, None)
        process(_wrapped(command),log,timeout=timeout,env=env)
        return None
    require_gpu('GPU Workbench', env)
    runtime=config['runtime'];binary=workbench_blender(runtime)
    if not binary or not config.get('gpu_lock'):
        raise ValueError('GPU Workbench requires runtime.workbench_blender (or runtime.blender) and gpu_lock')
    visibility_env = env.copy()
    # A legacy OpenGL wrapper must not override the requested hardware backend.
    for key in ('LIBGL_ALWAYS_SOFTWARE','__GLX_VENDOR_LIBRARY_NAME','LIBGL_DRIVERS_PATH',
                'MESA_LOADER_DRIVER_OVERRIDE','GALLIUM_DRIVER','VK_ICD_FILENAMES','VK_DRIVER_FILES'):
        env.pop(key,None)
    shared = config.get('_workbench_session')
    evidence_root = Path(shared['directory']) if shared is not None else log.parent / 'workbench_gpu'
    allocation = env.get('AHA3D_ALLOCATED_GPU_UUID', '')
    cancel = cancel_event.get() or config.get('_diagnostic_cancel')
    while True:
        with _locked_session(shared, cancel):
            previous = shared.get('binding') if shared is not None else None
            pin = shared.get('_pinned_gpu') if shared is not None else None
        evidence_root.mkdir(parents=True, exist_ok=True)
        probe_dir = Path(tempfile.mkdtemp(prefix='probe-', dir=evidence_root))
        gpus, visible_uuids = _visible_workbench_gpus(
            gpu_choices(runtime), probe_dir / 'nvml_visibility.log', timeout=timeout, env=visibility_env)

        def _candidate_gpus():
            with _locked_session(shared, cancel):
                pinned = _pinned_gpu(shared.get('binding'), shared.get('_pinned_gpu'), gpus, binary, allocation)
            return [pinned] if pinned is not None else list(gpus)

        slot_gpus = gpus
        if shared is not None and not allocation:
            slot_gpus = _candidate_gpus
        elif allocation:
            pinned = _pinned_gpu(previous, pin, gpus, binary, allocation)
            if pinned is None:
                pinned = _select_nvml(_probe_nvml(probe_dir / 'nvml_allocation.log', timeout=timeout, env=env),
                                      allocation, None).index
                if pinned not in gpus:
                    raise ValueError(f'Allocated NVIDIA GPU {pinned} is outside runtime GPU choices {gpus} '
                                     '(after applying CUDA_VISIBLE_DEVICES)')
            slot_gpus = [pinned]

        with ExitStack() as lease:
            gpu, compute_mode = lease.enter_context(workbench_slot(
                config['gpu_lock'], slot_gpus, episode=config.get('_workbench_episode', False),
                cancel=cancel, places=config.get('workbench_places'),
                yieldable=on_yield is not None, on_yield=on_yield))
            with _locked_session(shared, cancel):
                current = shared.get('binding') if shared is not None else None
                pin = shared.get('_pinned_gpu') if shared is not None else None
                pinned = _pinned_gpu(current, pin, gpus, binary, allocation)
                if pinned is not None and pinned != gpu:
                    continue
                expected_uuid = pin[1] if pin is not None else None
                cache_dir = _cache_root()
                binding = current
                cache_info = None
                cache_path = None
                evidence = probe_dir if shared is None else evidence_root
                rows = None
                if current is not None:
                    if _reusable_selector(current.get('device')):
                        evidence = Path(current['evidence_directory'])
                        cache_info = current._binding_cache
                        try:
                            nvml_devices = _probe_nvml_table(
                                probe_dir / 'nvml_binding_check.log', timeout=timeout, env=env)
                        except subprocess.TimeoutExpired:
                            if cancel is not None and cancel.is_set():
                                raise
                            rows = _probe_nvml(probe_dir / 'nvml_devices.log', timeout=min(timeout, 30), env=env)
                    else:
                        # Blender's numeric selectors are local to its device enumeration.
                        binding = None
                        evidence = probe_dir
                        rows = _probe_nvml(probe_dir / 'nvml_devices.log', timeout=timeout, env=env)
                    if rows is not None:
                        nvml_devices = _nvml_device_table((row.index, row.uuid) for row in rows)
                    expected_uuid = current['nvml_uuid'].casefold()
                    if (nvml_devices != current._nvml_devices or [gpu, expected_uuid] not in nvml_devices
                            or (visible_uuids and visible_uuids[gpu] != expected_uuid)):
                        if current._binding_cache is not None:
                            _evict_binding_cache(*current._binding_cache)
                        _clear_session_binding(shared)
                        raise ValueError(f'Workbench session GPU changed identity while admitting GPU {gpu}')
                elif shared is not None and (evidence / 'binding.json').is_file():
                    # Keep the original binding receipt intact on retry.
                    evidence = Path(tempfile.mkdtemp(prefix='retry-', dir=evidence))
                launch_env = dict(env)
                launch_env.update(gpu_env(gpu))
                launch_env.update(_shader_paths(cache_dir, evidence, gpu, lease))
                if current is not None and binding is not None and current.get('vulkan_uuid'):
                    launch_env['CUDA_VISIBLE_DEVICES'] = current['nvml_uuid']
                    matches = _vulkan_peer_matches(current, probe_dir / 'vulkaninfo_binding_check.log',
                                                   timeout=timeout, env=launch_env)
                    if not matches:
                        if matches is False:
                            _invalidate_binding_unlocked(shared, current, cache_info)
                        binding = cache_info = None
                        evidence = probe_dir
                if current is None and cache_dir is not None and Path(binary).is_file():
                    resolved_binary = Path(binary).resolve()
                    vulkan_env = sorted([key, value] for key, value in env.items()
                                        if key.startswith(('VK_', 'MESA_VK_', '__VK_'))
                                        or key in ('XDG_CONFIG_DIRS', 'XDG_DATA_DIRS'))
                    cache_key = dict(version=_BINDING_CACHE_VERSION, hostname=socket.gethostname(),
                                     boot_id=_boot_id(), binary=str(resolved_binary),
                                     binary_file=file_record(resolved_binary), gpu=gpu, allocation=allocation,
                                     cuda_device_order=env.get('CUDA_DEVICE_ORDER', ''), vulkan_env=vulkan_env)
                    cache_path = cache_dir / f'workbench_binding_{signature(cache_key)[:24]}.json'
                    # An active pin without a binding needs a fresh selector probe.
                    if pin is None:
                        rejected_entries = shared.get('_rejected_cache_entries', ()) if shared is not None else ()
                        binding, cache_info, available = _cached_binding(
                            cache_path, cache_key, binary, gpu, probe_dir, timeout=timeout, env=env,
                            launch_env=launch_env, cancel=cancel, rejected_entries=rejected_entries)
                        if not available:
                            cache_path = None
                if binding is None:
                    if rows is None:
                        rows = _probe_nvml(probe_dir / 'nvml_devices.log', timeout=timeout, env=env)
                        nvml_devices = _nvml_device_table((row.index, row.uuid) for row in rows)
                    target = _select_nvml(rows, allocation, gpu)
                    if target.index != gpu:
                        raise ValueError(f'Allocated NVIDIA GPU changed index while admitting GPU {gpu}')
                    uuid = target.uuid
                    if expected_uuid is not None and uuid.casefold() != expected_uuid:
                        _clear_session_binding(shared)
                        raise ValueError(f'Workbench session GPU changed identity while admitting GPU {gpu}')
                    if current is not None:
                        uuid = current['nvml_uuid']
                else:
                    uuid = binding['nvml_uuid']
                    if current is None:
                        nvml_devices = cache_info[1]['nvml_devices']
                if visible_uuids and visible_uuids[gpu] != uuid.casefold():
                    raise ValueError(f'GPU {gpu} no longer matches CUDA_VISIBLE_DEVICES after Workbench admission')

                launch_env['CUDA_VISIBLE_DEVICES'] = uuid
                if binding is None:
                    binding = _probe_binding(binary, probe_dir, rows, target, allocation, timeout=timeout,
                                             env=launch_env)
                    if cache_path is not None and _reusable_selector(binding.get('device')):
                        cached_entry = dict(cache_key=cache_key, binding=binding, nvml_devices=nvml_devices)
                        try:
                            with _binding_cache_lock(cache_path.parent, cancel) as acquired:
                                if acquired:
                                    write(cache_path, cached_entry)
                                    cache_info = (cache_path, cached_entry)
                        except OSError:
                            if cancel is not None and cancel.is_set():
                                raise
                            cache_info = None
                if binding is not current:
                    binding = _Binding(binding, nvml_devices=nvml_devices, cache=cache_info, session=shared)
                    binding.update(evidence_directory=str(evidence), probe_directory=str(probe_dir),
                                   compute_mode=compute_mode)
                    write(evidence / 'binding.json', binding)
                    if shared is not None:
                        shared['binding'] = binding
                if shared is not None:
                    lease.enter_context(_active_session_pin(shared, gpu, uuid, binary, allocation))
            selected=[str(binary),'--gpu-backend','vulkan','--gpu-device',binding['device'],
                '--gpu-device-no-fallback',*command[1:]]
            execution = _Binding(dict(binding, command=selected, compute_mode=compute_mode,
                                      probe_directory=str(probe_dir)),
                                 nvml_devices=nvml_devices, cache=cache_info, session=shared, session_binding=binding)
            receipt = (log.with_name('gpu_execution.json') if log.name in ('blender.log', 'extract.log')
                       else log.with_suffix('.gpu_execution.json'))
            write(receipt, execution)
            # The persistent server enforces the timeout per RPC and while idle. The stage
            # deadline still applies to the whole process in geometry_review.process.
            process_timeout = None if config.get('_diagnostic_cancel') is not None else timeout
            if on_admitted is not None:
                on_admitted(gpu, compute_mode)
            try:
                process(_wrapped(selected), log, timeout=process_timeout, env=launch_env)
            except BudgetStop:
                raise
            except BaseException as error:
                evict = isinstance(error, (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired))
                _invalidate_binding(shared, binding, cache_info if evict else None)
                raise
            return execution


def verify(worker, binding):
    if binding is None:
        return
    renderer = worker['renderer']
    hardware = f"{renderer.get('graphics_vendor', '')} {renderer.get('graphics_renderer', '')}"
    try:
        if 'NVIDIA' not in hardware.upper():
            raise ValueError('GPU Workbench did not report NVIDIA hardware; no software fallback')
        if str(renderer.get('graphics_backend')).upper() != 'VULKAN':
            raise ValueError('GPU Workbench must report the actual Vulkan backend')
        actual_uuid = renderer.get('graphics_device_uuid')
        expected_uuid = binding['nvml_uuid']
        if actual_uuid is None:
            if binding.get('multi_gpu') or binding.get('vulkan_uuid'):
                raise ValueError(f'GPU Workbench did not report a physical GPU UUID for Vulkan; expected {expected_uuid}')
        elif not isinstance(actual_uuid, str) or actual_uuid.casefold() != expected_uuid.casefold():
            raise ValueError(f'GPU Workbench reported physical GPU UUID {actual_uuid!r}; expected {expected_uuid}')
    except ValueError:
        session = getattr(binding, '_workbench_session', None)
        _invalidate_binding(session, getattr(binding, '_session_binding', binding),
                            getattr(binding, '_binding_cache', None))
        raise
    renderer['execution_device'] = 'gpu'
