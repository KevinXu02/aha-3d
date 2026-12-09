"""Send each appearance decision the inventory and rules it needs.

The baseline first request (d1, lighting proposal) quotes the whole compact inventory (every part of every
object with its photo box, all material parameters, renderer settings) and every shared rule: 85-127 k
characters, which Codex truncates before the model sees it. Here:

  d1  the lighting rules, the light and world table, emissive materials, the camera and each object's world
      bounds (from the geometry stage's scene summary)
  d2  (first review, which also asks for the texture proposal) adds the material context: object -> material
      slots and photo box, compact material parameters, the texture rules, the program-fit notes and the
      selection rules
  never  the per-part listing, the renderer block and the joint-proposal rules (the fixed stage has no joint
      proposals)

Every decision turn fails when its request reached the model truncated (improved.CheckedThread).
"""
import json
from pathlib import Path

from aha3d.engine import appearance
from aha3d.engine.improved import CheckedThread
from aha3d.io import read, write
from aha3d.workflow import appearance_agent as agent

# Anchors of the shared rule blocks (appearance_agent.rules), in order.
BLOCKS = (('general', None), ('texture', 'Texture phase:'), ('lighting', 'Lighting phase:'),
          ('planar', 'One planar_complete operation covers'), ('joint', 'Joint phase:'),
          ('fits', 'Program fits use no model call.'), ('selection', 'Selection is score-assisted'),
          ('allowance', 'Texture and joint: one initial plus one optional correction.'))
FIRST = ('general', 'lighting', 'allowance')
SECOND = ('texture', 'planar', 'fits', 'selection')

START = '''REQUEST d1_{first}_proposal. Attached: 1 the source photo; 2 the baseline render (original scene);
then the baseline photo/render crop sheets. LIGHTING INVENTORY (lights and world as saved; emissive materials with
their emission nodes; the camera; every object root with its world bounds in metres, to aim lights at): {inventory}{prefit}
Return proposal_json = your complete {first} proposal for the original scene, and notes. The material context for
the texture proposal comes with the next request.'''

MATERIAL = '''
MATERIAL CONTEXT for the texture proposal requested below (not sent before):
OBJECT MATERIALS (root: photo box [x0,y0,x1,y1] of its parts, material slot names of its parts): {objects}
MATERIAL PARAMETERS (per material: node type and name; base colour as linear RGB, roughness, metallic, and other
values only where set): {materials}
TEXTURE RULES: {texture}
PROGRAM FITS: {fits}
SELECTION RULES: {selection}'''


def split_rules(shared):
    """The shared rules cut at the BLOCKS anchors; None when an anchor is missing or out of order."""
    cuts = [0]
    for name, anchor in BLOCKS[1:]:
        if shared.count(anchor) != 1:
            return None
        cuts.append(shared.index(anchor))
    if cuts != sorted(cuts):
        return None
    cuts.append(len(shared))
    return {name: shared[a:b] for (name, _), a, b in zip(BLOCKS, cuts, cuts[1:])}


def round_all(value, digits=3):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [round_all(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: round_all(v, digits) for k, v in value.items()}
    return value


DEFAULTS = {'Metallic': 0.0, 'IOR': 1.5, 'Transmission Weight': 0.0, 'Emission Strength': 0.0, 'Alpha': 1.0,
            'Emission Color': [1.0, 1.0, 1.0, 1.0]}
NAMES = {'Base Color': 'color', 'Roughness': 'roughness', 'Metallic': 'metallic'}


def compact_materials(materials):
    out = {}
    for name, nodes in materials.items():
        rows = []
        for node in nodes if isinstance(nodes, list) else []:
            params = node.get('parameters') or {}
            row = dict(node=node.get('type'), name=node.get('name'))
            for key, value in params.items():
                if key in ('Base Color', 'Roughness', 'Metallic') or DEFAULTS.get(key, object()) != value:
                    value = value[:3] if key in ('Base Color', 'Emission Color') and isinstance(value, list) else value
                    row[NAMES.get(key, key)] = round_all(value)
            rows.append(row)
        out[name] = rows
    return out


def emissive(materials):
    """Materials with an emission node or a nonzero emission strength (lighting may set their strength)."""
    out = {}
    for name, nodes in materials.items():
        for node in nodes if isinstance(nodes, list) else []:
            params = node.get('parameters') or {}
            strength = params.get('Emission Strength', params.get('Strength'))
            if node.get('type') == 'EMISSION' or (isinstance(strength, (int, float)) and strength > 0):
                out.setdefault(name, []).append(dict(node=node.get('name'), type=node.get('type'),
                                                     strength=round_all(strength)))
    return out


def object_materials(roots):
    out = {}
    for root, parts in roots.items():
        boxes = [p['bbox_px'] for p in parts if p.get('bbox_px')]
        names = sorted({m['material'] for p in parts for m in p.get('materials') or [] if m.get('material')})
        box = [round(min(b[0] for b in boxes)), round(min(b[1] for b in boxes)), round(max(b[2] for b in boxes)),
               round(max(b[3] for b in boxes))] if boxes else None
        out[root] = dict(photo_box=box, materials=names)
    return out


def world_bounds(source_scene):
    """Per-root world bounds bound to the exact selected geometry version; never another version."""
    run = Path(source_scene).resolve().parents[1]
    manifest = run / 'run_manifest.json'
    selected = read(manifest).get('final_blend_source') if manifest.exists() else None
    if not selected or not selected.get('path'):
        raise ValueError('Selected geometry version is missing from ' + str(manifest))
    summary = Path(selected['path']).with_name('scene_summary.json')
    if not summary.is_file():
        raise ValueError('Selected geometry summary is missing: ' + str(summary))
    return [dict(id=r['id'], cls=r['semantic_class'], min=round_all(r['bbox_min'], 2), max=round_all(r['bbox_max'], 2))
            for r in read(summary)['roots'] if r.get('bbox_min')]


class Stage(appearance.Stage):
    def __init__(self, config, out, root, thread=None, model=None, effort=None):
        super().__init__(config, out, root, thread=thread, model=model, effort=effort)
        self.trim = bool(config.get('request_trim', True))
        self.material = None

    def start(self):
        super().start()
        if not isinstance(self.thread, CheckedThread):
            self.thread = CheckedThread(self.work / 'decisions', model=self.model, effort=self.effort)

    def parts(self):
        """The shared rule blocks, or None when this run keeps the baseline requests."""
        config, state = read(self.work / 'agent_config.json'), self.state()
        if not self.trim:
            return None, None
        shared = agent.rules(config, state, self.summary['compact_inventory'])
        return shared, split_rules(shared)

    def rules(self):
        text = super().rules()
        shared, blocks = self.parts()
        if not blocks:
            return text
        lighting_constraints = [line for line in blocks['joint'].splitlines()
                                if line.startswith('Light-group IDs cannot be ')]
        if len(lighting_constraints) != 1:
            raise ValueError('Reserved lighting group rule is missing or duplicated')
        return text.replace(shared, ''.join(blocks[k] for k in FIRST) + '\n' + lighting_constraints[0] + '\n', 1)

    def run(self):
        result_path = self.out / 'appearance_result.json'
        if result_path.exists():
            return read(result_path)
        self.start()
        shared, blocks = self.parts()
        if not blocks:
            write(self.work / 'fixed' / 'trim.json', dict(trimmed=False, reason='trimming disabled or rule anchors moved'))
            return super().run()
        state = self.state()
        order, roots = agent.STAGES, self.summary['roots']
        self.metric_note = ('[clip_cosine] higher better' if agent.selection_metric(state) == 'clip_only'
                            else '[clip_cosine higher better, lpips lower better]')
        first = order[0]
        inventory = read(self.summary['compact_inventory'])
        images = [self.summary.get('review_image') or self.summary['source_image'], self.summary['baseline_render'],
                  *self.summary['baseline_images']]
        fit = self.fit_input_lights()
        prefit = self.prefit_text(fit)
        images += [p for c in fit.get('candidates', {}).values() for p in c['images']]
        lighting = dict(lights=round_all(inventory.get('lighting_inventory')), emissive_materials=emissive(inventory.get('materials', {})),
                        camera=round_all(inventory.get('camera'), 4), objects=world_bounds(self.config_in['source_scene']),
                        coordinates=inventory.get('coordinate_conventions'))
        self.material = MATERIAL.format(
            objects=json.dumps(object_materials(inventory.get('roots', {})), separators=(',', ':')),
            materials=json.dumps(compact_materials(inventory.get('materials', {})), separators=(',', ':')),
            texture=blocks['texture'] + blocks['planar'], fits=blocks['fits'], selection=blocks['selection'])
        prompt = self.rules() + '\n\n' + START.format(first=first, inventory=json.dumps(lighting, separators=(',', ':')), prefit=prefit)
        write(self.work / 'fixed' / 'trim.json', dict(trimmed=True, first_request_chars=len(prompt), material_chars=len(self.material),
                                                     baseline_rules_chars=len(shared)))
        answer = self.ask(self.name('%s_proposal' % first), prompt, appearance.PROPOSAL, images=images,
                          validate=appearance.proposal_validator(first, roots))
        proposal, limitations = answer['proposal'], []
        for index, kind in enumerate(order[:2]):
            decision = self.stage(kind, proposal, order[1] if index == 0 else None, roots)
            limitations = decision['limitations']
            proposal = decision.get('proposal') if index == 0 else None
        return self.finish(limitations)

    def ask(self, name, prompt, schema, images=(), validate=None):
        if self.material and name.endswith('_review'):
            # The first review selects the lighting winner and asks for the texture proposal.
            prompt, self.material = prompt + self.material, None
        return super().ask(name, prompt, schema, images=images, validate=validate)


def run(config, out, root, *, thread=None, model=None, effort=None):
    stage = Stage(config, out, root, thread=thread, model=model, effort=effort)
    try:
        return stage.run()
    finally:
        if stage.thread is not None:
            stage.thread.close()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args(argv)
    try:
        result = run(read(args.config), args.out, args.root, model=args.model)
    except agent.AgentError as exc:
        print(json.dumps(dict(status='rejected', error=str(exc))))
        return 2
    print(json.dumps(dict(status='finalized', export_artifacts=result['export_artifacts'], usage=result.get('usage'))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
