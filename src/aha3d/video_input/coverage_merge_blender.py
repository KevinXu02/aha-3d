"""Replace semantic subtrees in the open parent scene with local Blender datablocks."""
import bpy

from aha3d.video_input.review_runner import owner


def replace_roots(scene, source, ids):
    ids = set(ids)

    def assigned(obj):
        root = owner(obj)
        return root is not None and root.get('instance_id') in ids

    parent = {obj.name: obj for obj in scene.objects}
    old = {name: obj for name, obj in parent.items() if assigned(obj)}

    # Link read-only first to locate assigned objects and any cross-root objects
    # they reference without make_local() duplicating the entire source scene.
    before_libs = set(bpy.data.libraries)
    with bpy.data.libraries.load(source, link=True) as (available, loaded):
        names = list(available.objects)
        loaded.objects = names.copy()
    linked = dict(zip(names, loaded.objects))
    target_names = [name for name, obj in linked.items() if obj is not None and assigned(obj)]
    target_name_set = set(target_names)
    found_ids = {linked[name].get('instance_id') for name in target_names if linked[name].get('instance_id')}
    other_linked = [(name, obj) for name, obj in linked.items() if obj is not None and name not in target_name_set]
    other_set = {obj for _, obj in other_linked}
    extra_names = []
    if other_linked:
        linked_users = bpy.data.user_map(subset=[obj for _, obj in other_linked])
        extra_names = [name for name, obj in other_linked if linked_users.get(obj, set()) - other_set]
    for lib in list(bpy.data.libraries):
        if lib not in before_libs:
            bpy.data.libraries.remove(lib)
    if found_ids != ids:
        raise ValueError('Missing assigned roots in child scene')

    # Append only the assigned subtrees plus their exact cross-root references.
    before_objs = set(bpy.data.objects)
    request_names = target_names + extra_names
    with bpy.data.libraries.load(source, link=False) as (available, loaded):
        loaded.objects = list(request_names)
    new = dict(zip(target_names, loaded.objects[:len(target_names)]))
    explicit_extras = dict(zip(extra_names, loaded.objects[len(target_names):]))
    keep = set(new.values())
    extra_set = set(explicit_extras.values())
    implicit_extras = [obj for obj in bpy.data.objects
                       if obj not in before_objs and obj not in keep and obj not in extra_set]

    # Rebind cross-root parenting, constraints and modifier references only for
    # objects that actually have surviving users outside the discarded set.
    def counterparts(objects):
        return {obj.get('instance_id'): obj for obj in objects.values() if obj.get('instance_id')}

    parent_roots, child_roots = counterparts(parent), counterparts(new)
    discard = set(old.values()) | extra_set | set(implicit_extras)
    extras = {obj: name for name, obj in explicit_extras.items()}
    extras.update((obj, obj.name) for obj in implicit_extras)
    users = bpy.data.user_map(subset=list(extras)) if extras else {}
    # Keeping an unmatched helper can make another helper reachable.
    while live := [obj for obj in extras if users[obj] - discard - {scene, scene.collection}]:
        for obj in live:
            name = extras.pop(obj)
            existing = parent_roots.get(obj.get('instance_id')) or parent.get(name)
            if existing is not None:
                obj.user_remap(existing)
            else:
                discard.remove(obj)
                if obj.name not in scene.objects:
                    scene.collection.objects.link(obj)
    for name, obj in old.items():
        replacement = child_roots.get(obj.get('instance_id')) or new.get(name)
        if replacement is not None:
            obj.user_remap(replacement)

    bpy.data.batch_remove(list(discard))
    for name, obj in new.items():
        obj.name = name
        if obj.name not in scene.objects:
            scene.collection.objects.link(obj)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    for lib in set(bpy.data.libraries) - before_libs:
        if not lib.users_id and not bpy.data.user_map(subset=[lib])[lib]:
            bpy.data.libraries.remove(lib)
