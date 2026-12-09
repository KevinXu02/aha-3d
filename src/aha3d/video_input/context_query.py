"""Selective, source-bound reads from a persisted object-context index.

This module returns metadata and paths to image evidence; the caller must attach
those images to the model. Paths and NPZ arrays are not themselves model input.
"""
from pathlib import Path
from copy import deepcopy
from itertools import count
import json

from aha3d.io import file_record, read
from aha3d.engine.decision import BOOLEAN, INTEGER, STRING, array, strict_object

FIELDS = frozenset({'geometry', 'relations', 'cameras', 'rgb', 'mask', 'depth', 'points'})
IMAGE_FIELDS = {'rgb': 'crop', 'mask': 'mask_crop', 'depth': 'depth_crop', 'points': 'points_view'}
DATA_FIELDS = {'depth': 'depth_data', 'points': 'points'}
QUERY_ITEM = strict_object(dict(id=STRING, fields=array(STRING), slots=array(INTEGER), offset=INTEGER,
                                include_supported=BOOLEAN, review_all_objects=BOOLEAN))
QUERY_RESPONSE = strict_object(dict(done=BOOLEAN, requests=array(QUERY_ITEM), reason=STRING))
PAGE_ACK = strict_object(dict(received=BOOLEAN))


def bounded_packet(packet, attachments, *, max_bytes=14000, max_images=8):
    """Preserve oversized metadata as explicit field fragments in the same conversation."""
    def size(value):
        return len(json.dumps(value, separators=(',', ':')).encode('utf-8'))
    if size([packet]) <= max_bytes and len(attachments) <= max_images:
        return [(packet, attachments)]
    original_order = packet.get('image_order', [])
    if len(original_order) != len(attachments):
        raise ValueError('Packet image order differs from attached evidence')
    header = dict(id=packet['id'], packet_format='field_fragments',
                  note='Entries preserve original JSON at each key/index path; image_order describes this page only.')
    chunks, entries = [], []

    def emit(path, value):
        nonlocal entries
        entry = dict(path=path, value=value)
        if size([dict(header, entries=[entry], image_order=[])]) > max_bytes - 256:
            if isinstance(value, dict) and value:
                for key, item in value.items():
                    emit(path + [key], item)
                return
            if isinstance(value, list) and value:
                for index, item in enumerate(value):
                    emit(path + [index], item)
                return
            if isinstance(value, str) and len(value) > 1:
                # Preserve long text, including Unicode, without cutting evidence.
                width = max(1, (max_bytes - 2048) // 12)
                pieces = [value[i:i + width] for i in range(0, len(value), width)]
                for index, piece in enumerate(pieces):
                    emit(path + [dict(text_part=index, text_parts=len(pieces))], piece)
                return
            raise ValueError('Evidence metadata exceeds the packet limit at ' + str(path))
        if entries and size([dict(header, entries=entries + [entry], image_order=[])]) > max_bytes - 256:
            chunks.append((dict(header, entries=entries, image_order=[]), []))
            entries = []
        entries.append(entry)

    for key, value in packet.items():
        if key != 'image_order':
            emit([key], value)
    if entries:
        chunks.append((dict(header, entries=entries, image_order=[]), []))
    for start in range(0, len(attachments), max_images):
        chunks.append((dict(header, entries=[], image_order=original_order[start:start + max_images]),
                       attachments[start:start + max_images]))
    for index, (part, _) in enumerate(chunks):
        part.update(fragment=index + 1, fragments=len(chunks))
        if size([part]) > max_bytes:
            raise ValueError('Fragment metadata exceeds the evidence page limit')
    return chunks


def support_group(index, identity):
    """Find declared and geometric support candidates without asserting contact.

    Source point bounds are incomplete, so overlapping objects above a surface
    are candidates, never confirmed dependents. Objects without bounds are
    explicitly unknown. Do not use this to transform authored geometry.
    """
    import numpy as np
    objects = index['objects']
    roots = [o for o in objects if o['id'] == identity]
    if len(roots) != 1:
        raise ValueError('Unknown or ambiguous exact object ID: ' + str(identity))
    root = roots[0]
    geometry = root.get('aggregate_visible_geometry')
    bounds = np.asarray(geometry['visible_bounds_2_98'], float) if geometry else None
    if bounds is not None and (bounds.shape != (2, 3) or not np.isfinite(bounds).all()):
        raise ValueError('Invalid support object bounds')
    declared, candidates, unknown, outside = [], [], [], []
    for obj in objects:
        if obj['id'] == identity:
            continue
        if obj.get('support_id') == identity:
            declared.append(obj['id'])
            continue
        child = obj.get('aggregate_visible_geometry')
        cb = np.asarray(child['visible_bounds_2_98'], float) if child else None
        if bounds is None or cb is None or cb.shape != (2, 3) or not np.isfinite(cb).all():
            unknown.append(obj['id'])
            continue
        # Tolerances are relative to this source object's *predicted* dimensions;
        # these bounds can include legs, miss an occluded support, or be noisy.
        size = np.maximum(bounds[1] - bounds[0], .001)
        margin = .15 * size[:2]
        overlap = np.all(cb[1, :2] >= bounds[0, :2] - margin) and np.all(cb[0, :2] <= bounds[1, :2] + margin)
        bottom_near_or_above_top = cb[0, 2] >= bounds[1, 2] - .25 * size[2]
        if overlap and bottom_near_or_above_top:
            candidates.append(obj['id'])
        else:
            outside.append(obj['id'])
    return dict(id=identity, declared=declared, geometric_candidates=candidates, unknown=unknown,
                excluded_by_bounds=outside,
                status='unverified hypotheses; not confirmed support or a complete contact graph',
                limitations=['Visible point bounds may omit objects or falsely group nearby/overhead objects.',
                             'Verify support and visibility in source views before moving objects together.'])


def query(index_path, identity, fields, slots=None, offset=0, limit=2, *, enforce_limits=True):
    """Read one exact ID and selected fields/views; return a paged evidence packet.

    An empty SLOTS means all observed views, paginated by OFFSET/LIMIT. Source
    views and artifact hashes are checked only when that evidence is requested.
    """
    path = Path(index_path).resolve()
    index, receipt = read(path), read(path.parent / 'receipt.json')
    if file_record(path) != receipt['index_file']:
        raise ValueError('Object context index changed after completion')
    fields = set(fields)
    if not fields or fields - FIELDS:
        raise ValueError('Choose known evidence fields: ' + ', '.join(sorted(FIELDS)))
    if (not isinstance(offset, int) or not isinstance(limit, int) or offset < 0 or limit < 1
            or (enforce_limits and limit > 4)):
        raise ValueError('offset must be nonnegative and limit must be between 1 and 4')
    matches = [o for o in index['objects'] if o['id'] == identity]
    if len(matches) != 1:
        raise ValueError('Unknown or ambiguous exact object ID: ' + str(identity))
    obj = matches[0]
    available = {v['slot']: v for v in obj['views']}
    if slots is not None and (len(slots) != len(set(slots)) or any(s not in available for s in slots)):
        raise ValueError('Requested slots must be distinct observed views of this object')
    ordered = [available[s] for s in slots] if slots else list(obj['views'])
    selected = ordered[offset:offset + limit]
    result = dict(id=obj['id'], name=obj['name'], semantic_class=obj['semantic_class'],
                  observation=obj['observation'], limitations=obj['limitations'],
                  observed_slots=list(available), requested_fields=sorted(fields), views=[], images=[], data_files=[],
                  next_offset=(offset + limit if offset + limit < len(ordered) else None))
    if 'geometry' in fields:
        result.update(aggregate_visible_geometry=obj.get('aggregate_visible_geometry'),
                      aggregate_status=obj.get('aggregate_status'))
    if 'relations' in fields:
        result.update(spatial_relations=obj.get('spatial_relations', []),
                      association_conflicts=obj.get('association_conflicts', []),
                      projected_candidates=obj.get('projected_candidates', []))
    if 'cameras' in fields:
        binding = read(path.parent / 'binding.json')
        camera = Path(index['cameras'])
        if not camera.is_file() or file_record(camera) != binding['input_binding']['cameras_file']:
            raise ValueError('Object context camera changed after completion')
    for view in selected:
        item = dict(slot=view['slot'], source_frame=view['source_frame'])
        if 'cameras' in fields:
            item.update({k: view.get(k) for k in ('K', 'c2w', 'declared_bbox_xyxy', 'crop_xyxy',
                                                  'crop_intrinsics', 'crop_size_wh')})
        if 'geometry' in fields:
            item['visible_geometry'] = view.get('visible_geometry')
        if 'mask' in fields:
            item.update({k: view.get(k) for k in ('mask_status', 'mask_evidence', 'mask_image_boundary')})
        if 'depth' in fields:
            item.update({k: view.get(k) for k in ('depth_range_camera_z', 'depth_size_wh', 'depth_valid_fraction_of_mask', 'depth_policy')})
        for field, key in IMAGE_FIELDS.items():
            if field not in fields:
                continue
            image = view.get(key)
            if not image:
                item[field + '_status'] = 'unavailable'
                continue
            if not Path(image).is_file() or file_record(image) != receipt['outputs'].get(image):
                raise ValueError('Requested object evidence changed after completion: ' + image)
            result['images'].append(dict(slot=view['slot'], field=field, path=image))
        for field, key in DATA_FIELDS.items():
            if field not in fields or not view.get(key):
                continue
            data = view[key]
            if not Path(data).is_file() or file_record(data) != receipt['outputs'].get(data):
                raise ValueError('Requested object evidence changed after completion: ' + data)
            result['data_files'].append(dict(slot=view['slot'], field=field, path=data))
        result['views'].append(item)
    return result


def compact_attachments(packet, obj, outputs):
    """Reuse producer cards when all three displayed fields were requested."""
    packet = deepcopy(packet)
    attachments = packet.get('images', [])
    if {'rgb', 'mask', 'depth'} <= set(packet.get('requested_fields', [])):
        for view in obj['views']:
            slot, card = view['slot'], view.get('evidence_card')
            present = {a['field'] for a in attachments if a['slot'] == slot}
            if card and {'rgb', 'mask', 'depth'} <= present:
                if not Path(card).is_file() or file_record(card) != outputs.get(card):
                    raise ValueError('Requested object evidence changed after completion: ' + card)
                attachments = [a for a in attachments if not
                               (a['slot'] == slot and a['field'] in {'rgb', 'mask', 'depth'})]
                attachments.append(dict(slot=slot, field='rgb_mask_depth_card', path=card))
    packet['images'] = attachments
    return packet


def prepared_query(index_path, identity, fields, slots=None, offset=0, limit=2, *,
                   include_supported=False, review_all_objects=False):
    """One host operation: compact cards and optional associated-object evidence.

    No nested model loop. The caller pages the resulting explicit attachments.
    Group members without observations in explicit requested slots remain metadata.
    """
    if type(include_supported) is not bool or type(review_all_objects) is not bool:
        raise ValueError('Group options must be booleans')
    if review_all_objects and not include_supported:
        raise ValueError('review_all_objects requires include_supported')
    path = Path(index_path).resolve()
    index, receipt = read(path), read(path.parent / 'receipt.json')
    objects = {o['id']: o for o in index['objects']}
    # query validates the source index, exact requested fields, slots and artifacts.
    primary = query(path, identity, fields, slots, offset, limit, enforce_limits=False)
    primary = compact_attachments(primary, objects[identity], receipt['outputs'])
    primary['display_policy'] = 'explicit_context_cards_v1'
    if not include_supported:
        return primary
    group = support_group(index, identity)
    primary['support_group'] = group
    members = group['declared'] + group['geometric_candidates']
    if review_all_objects:
        members += group['unknown'] + group['excluded_by_bounds']
    packets = []
    for member in dict.fromkeys(members):
        obj = objects[member]
        observed = {v['slot'] for v in obj['views']}
        selected = None if not slots else [s for s in slots if s in observed]
        relation = ('declared_unverified' if member in group['declared'] else
                    'geometry_candidate_unverified' if member in group['geometric_candidates'] else
                    'unknown' if member in group['unknown'] else 'excluded_by_bounds_unverified')
        if selected == []:
            packets.append(dict(id=member, group_relation=relation, status='unavailable',
                                reason='No observations in requested slots', images=[]))
            continue
        packet = query(path, member, fields, selected, 0, limit, enforce_limits=False)
        packet = compact_attachments(packet, obj, receipt['outputs'])
        packet['group_relation'] = relation
        packets.append(packet)
        primary['images'].extend(dict(image, source_id=member) for image in packet['images'])
    primary['members'] = packets
    return primary


def collect(index_path, ask, *, initial_images=(), source_slots=(), enforce_limits=True):
    """Let a decision thread ask for indexed evidence over multiple small turns.

    ASK(name, text, schema, images=..., validate=...) is the program-controlled
    decision function; the model never needs filesystem or shell access. At most
    eight object requests are accepted in one logical query. Explicit view
    lists are paged in full, without a total view, turn, or page budget.
    A support-group request expands declared and spatially plausible members,
    and lists unknowns for further inspection; large evidence is paged before
    the next decision. Return the last evidence and a provenance query log.
    """
    from aha3d.video_input.object_context import compact
    import json

    path = Path(index_path).resolve()
    index = read(path)
    if file_record(path) != read(path.parent / 'receipt.json')['index_file']:
        raise ValueError('Object context index changed after completion')
    summary = compact(index)
    instructions = ('Choose exact object IDs and fields to inspect from the on-disk source index. '
                    'Available fields: geometry, relations, cameras, rgb, mask, depth, points. '
                    'At most eight object requests per turn. Request any number of observed slots per object. '
                    'Set include_supported=true to request the support object plus all declared and '
                    'geometrically plausible associated objects; unknowns are listed separately. This is an unverified '
                    'candidate group, not proof of contact; check the RGB, masks and geometry. '
                    'Set review_all_objects=true with include_supported=true to inspect every indexed object '
                    'as an unverified candidate, including unknowns and objects excluded by bounds. '
                    'A single group query can exceed eight members; results arrive in multiple pages. '
                    'Use slots=[] to page through observed views and offset=0 for the first page. '
                    'The next result includes requested metadata and attached image evidence; '
                    'repeat as needed, then set done=true and requests=[]. '
                    'Only observed surfaces are measured; unobserved geometry remains unknown.\n')
    text = instructions + ('Source-photo attachment slots in order: ' + json.dumps(list(source_slots)) + '\n'
                           if initial_images else '')
    text += 'OBJECT INDEX: ' + json.dumps(summary, separators=(',', ':'))
    images = list(initial_images)
    if not enforce_limits:
        instructions = instructions.replace('At most eight object requests per turn. ', '')
        instructions = instructions.replace('results arrive in multiple pages.', 'results arrive together in this conversation.')
        text = instructions + ('Source-photo attachment slots in order: ' + json.dumps(list(source_slots)) + '\n'
                               if initial_images else '') + 'OBJECT INDEX: ' + json.dumps(summary, separators=(',', ':'))
    history, seen, final = [], set(), ''

    def prepare_pages(requests, packets_by_request):
        results, all_images, seen_members = [], [], set()
        outputs = read(path.parent / 'receipt.json')['outputs']
        for request in requests:
            key = json.dumps(request, sort_keys=True, separators=(',', ':'))
            for original in packets_by_request[key]:
                packet = deepcopy(original)
                member_key = (packet['id'], tuple(request['fields']), tuple(v['slot'] for v in packet['views']))
                if member_key in seen_members:
                    continue
                seen_members.add(member_key)
                obj = next(o for o in index['objects'] if o['id'] == packet['id'])
                packet = compact_attachments(packet, obj, outputs)
                attachments = packet.pop('images')
                packet['image_order'] = [dict(slot=i['slot'], field=i['field']) for i in attachments]
                packet['available_data'] = [dict(slot=i['slot'], field=i['field']) for i in packet.pop('data_files')]
                parts = (bounded_packet(packet, [i['path'] for i in attachments]) if enforce_limits
                         else [(packet, [i['path'] for i in attachments])])
                for part, images in parts:
                    results.append(part)
                    all_images.append(images)
        pages, page, page_images = [], [], []
        if not enforce_limits:
            return results, [(results, [image for attached in all_images for image in attached])]
        for packet, attached in zip(results, all_images):
            candidate = page + [packet]
            too_large = len(json.dumps(candidate, separators=(',', ':')).encode('utf-8')) > 14000
            if page and (len(candidate) > 8 or len(page_images) + len(attached) > 8 or too_large):
                pages.append((page, page_images)); page, page_images = [], []
            page.append(packet); page_images.extend(attached)
        if page:
            pages.append((page, page_images))
        return results, pages

    for number in count():
        validated_packets, prepared = {}, {}
        def validate(value):
            requests = value['requests']
            if (enforce_limits and len(requests) > 8) or (value['done'] and requests) or (not value['done'] and not requests):
                raise ValueError('Provide evidence requests, or finish with done=true and no requests')
            fingerprints = [json.dumps(r, sort_keys=True, separators=(',', ':')) for r in requests]
            if len(set(fingerprints)) != len(fingerprints) or any(f in seen for f in fingerprints):
                raise ValueError('The same request has already been returned')
            for request in requests:
                if request['review_all_objects'] and not request['include_supported']:
                    raise ValueError('review_all_objects requires include_supported')
                key = json.dumps(request, sort_keys=True, separators=(',', ':'))
                if key in validated_packets:
                    continue
                group = support_group(index, request['id']) if request['include_supported'] else None
                members = [request['id']] + (group['declared'] + group['geometric_candidates'] if group else [])
                if group and request['review_all_objects']:
                    members += group['unknown'] + group['excluded_by_bounds']
                packets = []
                for member in members:
                    entry = next(o for o in index['objects'] if o['id'] == member)
                    observed = {v['slot'] for v in entry['views']}
                    slots = request['slots'] if member == request['id'] else [s for s in request['slots'] if s in observed]
                    offset = request['offset'] if member == request['id'] else 0
                    page_size = 2 if enforce_limits else max(1, len(slots) or len(entry['views']))
                    offsets = range(offset, max(offset + 1, len(slots)), page_size)
                    for start in offsets:
                        packet = query(path, member, request['fields'], slots=slots, offset=start,
                                       limit=page_size, enforce_limits=enforce_limits)
                        if group:
                            packet['group_relation'] = ('requested_support' if member == request['id'] else
                                'declared_unverified' if member in group['declared'] else
                                'geometry_candidate_unverified' if member in group['geometric_candidates'] else
                                'unknown' if member in group['unknown'] else 'excluded_by_bounds_unverified')
                            if member == request['id'] and start == offset:
                                packet['support_group'] = group
                        packets.append(packet)
                validated_packets[key] = packets
            if requests and prepared.get('fingerprints') != tuple(fingerprints):
                results, pages = prepare_pages(requests, validated_packets)
                prepared.update(results=results, pages=pages, fingerprints=tuple(fingerprints))
            return value

        answer = ask('d0_context_query_%02d' % (number + 1), text, QUERY_RESPONSE,
                     images=images, validate=validate)
        # Thread.ask returns cached validated answers without invoking validate.
        # Reconstruct deterministic packets on both fresh and resumed calls.
        validate(answer)
        if answer['done']:
            return dict(summary=summary, history=history, final_text=final, final_images=images, status='model_done')
        results, pages = prepared['results'], prepared['pages']
        for request in answer['requests']:
            seen.add(json.dumps(request, sort_keys=True, separators=(',', ':')))
        history.append(dict(requests=answer['requests'], results=results, page_count=len(pages)))
        for page_index, (contents, attachments) in enumerate(pages[:-1]):
            page_text = ('SOURCE OBJECT EVIDENCE PAGE %d/%d (more pages follow): ' % (page_index + 1, len(pages)) +
                         json.dumps(contents, separators=(',', ':')) + '\nAcknowledge receipt; do not decide yet.')
            def ack(value):
                if not value['received']:
                    raise ValueError('Evidence page must be acknowledged before continuing')
                return value
            response = ask('d0_context_page_%02d_%02d' % (number + 1, page_index + 1), page_text, PAGE_ACK,
                           images=attachments, validate=ack)
            ack(response)  # Cached acknowledgements also bypass Thread.ask validators.
        contents, images = pages[-1]
        final = ('REQUESTED SOURCE OBJECT EVIDENCE PAGE %d/%d: ' % (len(pages), len(pages)) +
                 json.dumps(contents, separators=(',', ':')))
        text = instructions + final
