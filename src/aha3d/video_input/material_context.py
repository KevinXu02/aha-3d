"""Deliver complete material data by exact-ID queries instead of inline listings."""
import copy
import json
from pathlib import Path
import shlex

from aha3d.io import read


def material_reference(stage):
    from .material_inventory import summary
    bundle = copy.deepcopy(stage._context_bundle)
    bundle.update(frames=read(stage.config['frames']), cameras=read(stage.config['cameras']))
    full = stage._context_file('lazy_inventory.json', json.dumps(bundle, indent=2) + '\n')
    index = summary(bundle)
    root_ids = [r['id'] for r in index['roots']]
    if set(root_ids) != set(bundle['inventory']['roots']) or len(root_ids) != len(set(root_ids)):
        raise ValueError('Lazy inventory index changed the set of exact root IDs')
    index_path = stage._context_file('lazy_inventory_index.json', json.dumps(index, indent=2) + '\n')
    program = Path(stage.root) / 'src/aha3d/video_input/material_inventory.py'
    if not program.is_file():
        raise ValueError('Required read-only inventory query tool is missing: ' + str(program))
    command = shlex.join([stage.config['runtime']['python'], str(program), '--catalog', full])
    text = ('\nMATERIAL INVENTORY: READ DETAILS ON DEMAND. The complete inventory remains at ' + full +
            '. Read its compact index at ' + index_path + ' (or run `' + command + ' summary`). '
            'The index contains EVERY root ID, semantic label, material count and relevant view slots. '
            'Use the enabled local tools to fetch full details only for the roots, materials and frames you need. '
            'Do not load or echo the entire material/part listing by default. Exact queries: `' + command +
            ' root ROOT_ID`; `' + command + " material 'EXACT MATERIAL NAME'`; `" + command +
            ' view ROOT_ID SLOT`; `' + command + ' frame SLOT`. '
            'Material names and slot numbers must match the queried inventory exactly; photo coordinates are native top-left pixels. '
            'No inventory entry is omitted from the complete file. All original proposal, root-coverage, source-evidence, '
            'schema, validation and operation-budget rules still apply. Return the unchanged structured decision schema.\n')
    return text
