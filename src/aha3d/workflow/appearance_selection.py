"""Immutable appearance candidates and conservative, evidence-bound selection."""
import copy
from pathlib import Path

from aha3d.io import digest


def _bindings(paths):
    return [{'path': str(Path(p).resolve()), 'sha256': digest(p)} for p in paths]


def verify(candidate):
    for binding in candidate['files']:
        if digest(binding['path']) != binding['sha256']:
            raise ValueError('Appearance candidate changed: '+binding['path'])


def remember(state, candidate_id, item, texture_id, lighting_id):
    """Retain a complete saved state; callers have already verified its invariants."""
    paths = [item[key] for key in ('scene', 'render', 'report', 'recipe', 'inventory') if item.get(key)]
    candidate = dict(id=candidate_id, item=copy.deepcopy(item), texture_id=texture_id,
                     lighting_id=lighting_id, files=_bindings(paths))
    candidates = state.setdefault('candidates', {})
    if candidate_id in candidates and candidates[candidate_id] != candidate:
        raise ValueError('Immutable appearance candidate cannot be overwritten: '+candidate_id)
    candidates[candidate_id] = candidate
    return candidate


