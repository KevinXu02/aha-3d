"""Explicit CPU or uniquely bound NVIDIA/Vulkan Workbench execution."""
import csv
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from .io import write
from .runtime import gpu_choices, gpu_env, require_gpu, workbench_slot
from .video_input.geometry_review import process


def _nvml_row(nvml_text):
    rows = list(csv.reader(nvml_text.strip().splitlines()))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError('Workbench GPU requires exactly one visible NVIDIA GPU')
    return [value.strip() for value in rows[0]]


def select_nvidia(vulkan_text, nvml_text, allocation=''):
    identity, bus, pci, name, index = _nvml_row(nvml_text)
    value = int(pci, 16); vendor, product = '%04x'%(value & 0xffff), '%04x'%((value >> 16) & 0xffff)
    if not identity.startswith('GPU-') or not bus or vendor != '10de' or 'NVIDIA' not in name.upper():
        raise ValueError('Incomplete or non-NVIDIA NVML identity')
    if allocation:
        assigned=allocation.strip()
        if assigned not in (index,identity):
            raise ValueError('Slurm allocated GPU does not match the sole NVML device index/UUID')
    devices=[]
    for line in vulkan_text.splitlines():
        if 'NVIDIA' not in line.upper():continue
        match=re.search(r'(?i)\b([0-9a-f]{4}/[0-9a-f]{4}/[0-9a-f]+)\b',line)
        if match:
            device=match.group(1).lower();devices.append((device,device.split('/')[:2]==[vendor,product]))
        else:
            match=re.search(r'^\s*(\d+)\s*[:.)].*NVIDIA',line,re.I)
            if not match:raise ValueError('Unrecognized NVIDIA Vulkan device listing')
            devices.append((match.group(1),name.upper() in line.upper()))
    if len(devices)!=1 or not devices[0][1]:
        raise ValueError('Require one Vulkan NVIDIA device matching the sole NVML GPU')
    return dict(backend='vulkan',device=devices[0][0],no_fallback=True,nvml_uuid=identity,
        nvml_bus=bus,nvml_pci=pci,nvml_name=name,nvml_index=index,allocation=allocation or None,
        binding_rule='Unique visible NVML/Vulkan NVIDIA device with matching PCI model or full name; no claim that CUDA masks Vulkan')


def workbench_blender(runtime):
    """Resolve the Workbench Blender binary, falling back to runtime.blender."""
    return runtime.get('workbench_blender') or runtime.get('blender')


def _wrapped(command):
    return [sys.executable, '-m', 'aha3d.xvfb_guard', *command]


def run(config, command, log, *, env):
    """Preserve original CPU rendering; opt-in GPU uses an explicit raw binary."""
    device=config.get('workbench_device','cpu')
    if device not in ('cpu','gpu'):raise ValueError('workbench_device must be cpu or gpu')
    env=dict(env);log=Path(log);timeout=config.get('blender_timeout',2400)
    if device=='cpu':
        env.update(CUDA_VISIBLE_DEVICES='',LIBGL_ALWAYS_SOFTWARE='1',__GLX_VENDOR_LIBRARY_NAME='mesa')
        driver=config.get('scope_software_gl_dri')
        if driver:
            if not (Path(driver)/'swrast_dri.so').is_file():raise ValueError('Configured software GL driver is missing')
            env['LIBGL_DRIVERS_PATH']=str(driver)
        process(_wrapped(command),log,timeout=timeout,env=env)
        return None
    require_gpu('GPU Workbench')
    runtime=config['runtime'];binary=workbench_blender(runtime)
    if not binary or not config.get('gpu_lock'):
        raise ValueError('GPU Workbench requires runtime.workbench_blender (or runtime.blender) and gpu_lock')
    # A legacy OpenGL wrapper must not override the requested hardware backend.
    for key in ('LIBGL_ALWAYS_SOFTWARE','__GLX_VENDOR_LIBRARY_NAME','LIBGL_DRIVERS_PATH',
                'MESA_LOADER_DRIVER_OVERRIDE','GALLIUM_DRIVER','VK_ICD_FILENAMES','VK_DRIVER_FILES'):
        env.pop(key,None)
    shared=config.get('_workbench_session')
    evidence=Path(shared['directory']) if shared is not None else log.parent/'workbench_gpu'
    evidence.mkdir(parents=True,exist_ok=True)
    binding = shared.get('binding') if shared is not None else None
    gpus = gpu_choices(runtime)
    if '{gpu}' not in str(config['gpu_lock']):
        gpus = gpus[:1]
    if binding is None:
        # NVML sees the physical allocation independently of CUDA_VISIBLE_DEVICES.
        # Identify it before competing for a place, even when runtime.gpus lists several.
        nvml = evidence/'nvml_devices.log'
        process(['nvidia-smi',
            '--query-gpu=uuid,pci.bus_id,pci.device_id,name,index', '--format=csv,noheader'],
            nvml, timeout=min(timeout, 30), env=env)
        nvml_text = nvml.read_text()
        gpu = int(_nvml_row(nvml_text)[4])
        if gpu not in gpus:
            raise ValueError('GPU lock/admitted index differs from the sole NVML GPU')
    else:
        gpu = binding['admitted_cuda_index']
        if gpu not in gpus or binding['binary'] != str(binary):
            raise ValueError('Workbench GPU admission changed within one diagnostic call')
        binding = dict(binding)

    place = workbench_slot(config['gpu_lock'], gpu, episode=config.get('_workbench_episode', False),
                           cancel=config.get('_diagnostic_cancel'))
    with place, TemporaryDirectory(prefix='aha3d-workbench-') as cache:
        for key,name in [('XDG_CACHE_HOME','xdg'),('__GL_SHADER_DISK_CACHE_PATH','shader')]:
            folder = Path(cache) / name
            folder.mkdir()
            env[key] = str(folder)
        env.update(gpu_env(gpu))
        if binding is None:
            listing=evidence/'vulkan_devices.log'
            process(_wrapped([str(binary),'--gpu-backend','vulkan','--gpu-device','help','-b']),
                listing,timeout=min(timeout,90),env=env)
            # SLURM_JOB_GPUS is a node-global number, not the job's NVML index.
            binding=select_nvidia(listing.read_text(),nvml_text,env.get('AHA3D_ALLOCATED_GPU_UUID',''))
            binding.update(admitted_cuda_index=gpu,binary=str(binary),evidence_directory=str(evidence))
            write(evidence/'binding.json',binding)
            if shared is not None:shared['binding']=dict(binding)
        selected=[str(binary),'--gpu-backend','vulkan','--gpu-device',binding['device'],
            '--gpu-device-no-fallback',*command[1:]]
        binding.update(command=selected)
        write(log.parent/'gpu_execution.json',binding)
        # The persistent server enforces the timeout per RPC and while idle. The stage
        # deadline still applies to the whole process in geometry_review.process.
        process_timeout = None if config.get('_diagnostic_cancel') is not None else timeout
        process(_wrapped(selected),log,timeout=process_timeout,env=env)
    return binding


def verify(worker, binding):
    if binding is None:return
    renderer=worker['renderer']
    actual=str(renderer.get('graphics_vendor',''))+' '+str(renderer.get('graphics_renderer',''))
    if 'NVIDIA' not in actual.upper():raise ValueError('GPU Workbench did not report NVIDIA hardware; no software fallback')
    backend=renderer.get('graphics_backend')
    if str(backend).upper()!='VULKAN':raise ValueError('GPU Workbench must report the actual Vulkan backend')
    renderer.update(execution_device='gpu',graphics_device_uuid=binding['nvml_uuid'])
