"""Bind the source dependencies of a stage, without importing its GPU runtimes."""
import ast
from functools import lru_cache
from pathlib import Path
import importlib.util

from aha3d.io import file_record


@lru_cache(maxsize=2048)
def _source(path, size, mtime_ns):
    return ast.parse(path.read_bytes(), filename=str(path))


def source_dependencies(root, modules):
    root = Path(root).resolve()
    @lru_cache(maxsize=None)
    def locate(name):
        if name.startswith('aha3d'):
            base = root/'src'/name.replace('.', '/')
        elif name.startswith('tools.'):
            base = root/name.replace('.', '/')
        else:
            return None
        for path in (base.with_suffix('.py'), base/'__init__.py'):
            if path.is_file(): return path
        return None
    pending = list(modules); seen = set(); code = {}
    while pending:
        name = pending.pop()
        if name in seen: continue
        seen.add(name)
        path = locate(name)
        if path is None:
            raise ValueError('Missing stage source dependency: '+name)
        metadata = file_record(path)
        tree = _source(path, **metadata)
        code[str(path.relative_to(root))] = metadata
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        candidates = set()
        for i in range(1, len(name.split('.'))):
            parent = '.'.join(name.split('.')[:i])
            if locate(parent): candidates.add(parent)
        # CLI/pipeline dispatchers have separate entrypoint bindings. They are
        # not dependencies of the appearance functions called by a controller.
        def imports(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ('main','pipeline_stage'):
                return
            yield node
            for child in ast.iter_child_nodes(node): yield from imports(child)
        for node in imports(tree):
            if isinstance(node, ast.Import):
                candidates.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                if node.level:
                    module = importlib.util.resolve_name('.'*node.level+module, package)
                elif not module.startswith(('aha3d','tools.')) and locate(package+'.'+module):
                    module = package+'.'+module
                candidates.add(module)
                candidates.update(module+'.'+a.name for a in node.names if a.name!='*')
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(('aha3d.','tools.')):
                candidates.add(node.value)
        pending.extend(n for n in candidates if locate(n) and n not in seen)
    return dict(sorted(code.items()))


# Blender workers are launched by filename rather than Python imports.
APPEARANCE_WORKERS = (
    'source_texture_blender', 'appearance_blender', 'appearance_basis_blender',
    'appearance_mix_blender', 'appearance_joint_blender',
    'appearance_transparency_blender', 'appearance_ablation_blender',
)


def appearance_code(root):
    return source_dependencies(root, [
        'aha3d.workflow.appearance_refinement', 'aha3d.workflow.appearance_agent',
        'aha3d.workflow.appearance_v3', 'aha3d.video_input.appearance',
        'aha3d.video_input.fixed_appearance',
        'aha3d.video_input.views_blender', 'aha3d.workflow.appearance_metrics',
        'aha3d.blender.gpu_execution',
        *['aha3d.appearance.' + name for name in APPEARANCE_WORKERS],
    ])
