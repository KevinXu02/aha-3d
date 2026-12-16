"""File metadata for named producer outputs consumed after an operation."""
from pathlib import Path

from aha3d.io import file_record, read


def records(paths):
    return {str(path): file_record(path) for path in set(paths) if path}


def candidate_files(path):
    record = read(path)
    files = records([path, record['scene'], record.get('camera')])
    files.update(record.get('dependencies', {}))
    for key in ('shell_state', 'shell_layout', 'aperture_manifest'):
        bound = record.get(key)
        if bound and 'file' in bound:
            files[bound['path']] = bound['file']
    return files


def review_paths(details, data):
    info = read(details)
    here = Path(__file__).parent
    return [details, data.frames_path, data.cameras_path, here/'quick_review.py',
            here.parent/'blender/room_probe.py', here.parent/'blender/placement_check.py',
            *info['inputs'], *(item['path'] for item in info['images'])]


def depth_paths(result):
    paths = [result.get('report')]
    paths.extend(row['path'] if isinstance(row, dict) else row for row in result.get('roi_images', []))
    paths.extend(row.get('residuals') for row in result.get('frames', []))
    for panel in result.get('panels', {}).values():
        paths.extend([panel.get('image'), panel.get('ranked_image'), panel.get('regions')])
    return paths


def rgb_paths(result):
    return [frame[key] for frame in result.get('frames', []) for key in ('source', 'render') if frame.get(key)]


def diagnostics(result, plan, folder, data):
    paths = [plan, folder/'diagnostics/result.json', *result['images']]
    paths.extend([Path(__file__).with_name(name) for name in
                  ('refinement_diagnostics.py', 'diagnostic_batch.py', 'change_feedback.py',
                   'refinement_feedback.py', 'evidence_display.py', 'image_errors.py')])
    if result['objects']:
        paths.extend([data.frames_path, data.cameras_path])
    files = {}
    for side in ('candidate', 'before'):
        if result['objects'] and result.get(side):
            files.update(candidate_files(result[side]))
    for change in result.get('changes', []):
        paths.append(change.get('card'))
    xray_receipts = set()
    for row in result['objects']:
        paths.extend([row['details'], *row['images']])
        if row.get('review'):
            paths.extend(review_paths(row['review'], data))
        paths.extend(image['path'] for image in row.get('evidence_catalog', []))
        for recipe in row.get('zoom_recipes', []):
            if recipe.get('xray'):
                xray_receipts.add(Path(recipe['xray']).parent/'receipt.json')
            paths.extend(recipe.get(key) for key in ('source', 'before', 'after', 'xray'))
        for depth in row['producers'].get('signed_depth', []):
            if depth.get('receipt'):
                paths.append(depth['receipt'])
                files.update(read(depth['receipt'])['artifacts'])
        for side in ('before', 'after'):
            paths.extend(rgb_paths(row['producers'].get('rgb', {}).get(side, {})))
    for path in xray_receipts:
        # Paired change cards reopen the native receipt, its camera binding and sample data.
        if path.is_file():
            paths.append(path)
            receipt = read(path)['result']
            paths.append(receipt.get('binding'))
            paths.extend(image['path'] for image in receipt.get('images', []))
            for target in receipt.get('target_images', []):
                paths.extend([target['path'], target.get('data')])
    if result.get('batch'):
        paths.append(result['batch'])
        for entry in read(result['batch'])['records']:
            files.update(entry.get('depth', {}).get('files', {}))
            for kind in ('rgb', 'panel'):
                if kind in entry:
                    paths.append(entry[kind])
                    receipt = read(entry[kind])
                    files.update(receipt['artifacts'])
    files.update(records(paths))
    return files
