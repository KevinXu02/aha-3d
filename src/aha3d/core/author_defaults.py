"""Minimal default prompt snippets and Codex feature flags for authoring/appearance runs."""

RECIPE = '''Run Blender synchronously using the JOB WAITING recipe below.

JOB WAITING. Run every job that may exceed 30 s (Blender authoring, inspect,
regions, export, validation renders) inside ONE exec cell that writes all job
output to a log and loops until the job exits:
  let r = await tools.exec_command({cmd: "CMD > LOG 2>&1; echo EXIT=$?", yield_time_ms: 30000, max_output_tokens: 300});
  while (r.session_id !== undefined && !/EXIT=/.test(r.output || "")) r = await tools.write_stdin({session_id: r.session_id, chars: "", yield_time_ms: 30000, max_output_tokens: 300});
  text(r.output);
If the cell reports "Script running with cell ID N", call the wait tool once with
{"cell_id": "N", "yield_time_ms": 1800000}; call it again only if it returns
while the cell is still running. Never poll with tail, ps, sleep, or short
write_stdin/wait calls. After EXIT=0 read only the files you need; after a
failure read `tail -n 40 LOG`. Independent jobs may run in the same cell.'''

AGENT_RECIPE = '''
JOB WAITING. apply, fit, compare, select lighting and finalize run Blender and GPU
metrics for minutes. Run each in ONE exec cell that collects all output and loops until exit:
  let r = await tools.exec_command({cmd: "$A apply ...; echo EXIT=$?", yield_time_ms: 30000, max_output_tokens: 8000});
  let out = r.output || "";
  while (r.session_id !== undefined && !/EXIT=/.test(out)) { r = await tools.write_stdin({session_id: r.session_id, chars: "", yield_time_ms: 30000, max_output_tokens: 8000}); out += r.output || ""; }
  text(out);
If the cell reports "Script running with cell ID N", call the wait tool once with
{"cell_id": "N", "yield_time_ms": 1800000}; again only if it returns while still
running. Never poll with short write_stdin/wait calls.
'''

UNUSED_FEATURES = (
    'multi_agent', 'plugins', 'apps', 'image_generation', 'browser_use', 'computer_use',
    'tool_suggest', 'skill_search', 'goals', 'in_app_browser', 'remote_plugin',
)

IMAGE_BUDGET = '''
IMAGE BUDGET. Every viewed image stays in context for the rest of the thread.
Review through combined, downscaled images: per version at most the overview
sheet, the per-object sheets and one source-vs-render comparison (build one with
PIL if no shared command exists, max 1600 px wide). Open an individual
full-size image only to resolve a specific doubt, and never view the same image
twice.
'''


def disable_flags():
    return [part for feature in UNUSED_FEATURES for part in ('--disable', feature)]
