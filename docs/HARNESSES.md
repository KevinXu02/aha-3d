# Agent harnesses

A **harness** is the program AHA starts to run a model and its tools. A **model** is the model ID understood by that program. For example, `omp` can select `openai-codex/gpt-6.3-astra` while the Codex adapter calls the same model `gpt-6.3-astra`.

AHA now uses the [Agent Client Protocol](https://agentclientprotocol.com/) (ACP) by default. The default `codex` harness starts `codex-acp`. **To keep the existing Codex CLI and app-server behavior**, use `--native` on `prep`, `check-config` and `run`, or set `"harness": "native"` in `run.json`. Prep reads its own command-line options.

## Choose one harness

Install the Python pipeline dependencies from [Setup](SETUP.md). Install the agent you want, sign in through that agent and make its command available in the environment that launches AHA.

| Run setting | Local command | Installation or reference |
| --- | --- | --- |
| `codex` (default) | `codex-acp` | [Codex ACP adapter](https://github.com/agentclientprotocol/codex-acp) · `npm install -g @agentclientprotocol/codex-acp` |
| `omp` | `omp acp` | [Oh My Pi](https://github.com/can1357/oh-my-pi) |
| `claude` | `claude-agent-acp` | [Claude Agent ACP adapter](https://github.com/agentclientprotocol/claude-agent-acp) · `npm install -g @agentclientprotocol/claude-agent-acp` |
| `opencode` | `opencode acp` | [OpenCode ACP](https://opencode.ai/docs/acp/) |
| `native` | `codex` | [Codex CLI](https://github.com/openai/codex) with its own app-server and `exec` |

Start with `configs/run.example.json` or `configs/run.minimum.example.json`, supply your calibrated inputs and choose a new output directory. This example uses OpenCode for every role without an explicit harness.

```bash
aha3d check-config --config runs/my_room/run.json --harness opencode --probe-agents
aha3d run --config runs/my_room/run.json --harness opencode --dry-run
aha3d run --config runs/my_room/run.json --harness opencode
```

The first command opens a disposable session for each selected ACP harness and checks advertised image support and model IDs. For native Codex it only checks for the executable. A probe can start local programs and contact their services. It sends no scene files or model prompt. It cannot prove the chosen model can see images, that an account has credits, or that Blender commands will be allowed. The second command prints the resolved pipeline without starting agents. The third starts the run.

For new inputs, use the same choice on `aha3d prep --source data/my_room.mp4 --out data/my_room/pi3x --harness opencode`. This selects the agent for anomaly repair and multi-room partitioning. Prep records the choice in any run files it generates.

## Mix harnesses by role

Merge these fields into a Complete run file. Keep your existing input, runtime and output fields.

```json
{
  "harness": "omp",
  "geometry": {
    "harness": "codex",
    "model": "gpt-6.3-astra",
    "shell_stage": {
      "enabled": true,
      "harness": "omp",
      "model": "openai-codex/gpt-6.3-astra"
    },
    "coverage_mode": "parallel",
    "parallel_workers": 2,
    "workers": {"harness": "claude", "reasoning_effort": "high"},
    "merge": {"harness": "codex"}
  },
  "appearance": {"harness": "opencode"}
}
```

1. OMP inventories the photographs and prepares the shell. In separate mode the initial inventory and shell fit can run concurrently. With the shell disabled its settings still select the inventory agent. Shared mode requires the same harness and model as geometry.
2. Codex proposes geometry operations. AHA validates each answer, executes the operation and checks the resulting revision in Blender.
3. If the controller dispatches zones, up to two Claude sessions edit independent copies of the same verified parent. Blender merges the eligible edits by object ID. The explicit `merge` setting starts a separate Codex conversation to review the result.
4. OpenCode edits materials and lighting on a copy. AHA checks the retained geometry and cameras, then optionally compares fitted variants on reserved views.

For Minimum Mode, set `minimum.harness` or inherit the run default. Each round gets a new session. A second round receives the verified first scene and its report.

### How settings resolve

- `--harness NAME` or `--native` replaces the run default. A stage can override it. Workers, inventory, shell and merge inherit from geometry unless configured separately.
- Codex defaults to `gpt-6.3-astra`. Other agents use their own default, or inherit a model from a parent using the same harness. Choose a vision-capable model with local file and command tools. AHA checks explicit model IDs against the agent's ACP options.
- On a Complete run, `--model` applies to geometry, shell and appearance on the same harness and to workers and merge using the geometry model. On an appearance-only or Minimum run it selects that stage's model.
- AHA requests `reasoning_effort` and the optional `service_tier: "fast"` when advertised. Other agents keep their settings. Check the `settings` event in the turn log for the actual values.

## Register another ACP agent

Add a command array to `configs/runtime.local.json`. The executable runs directly with the listed arguments. There is no shell expansion of arguments. Keep credentials in the harness's own login environment.

```json
{
  "harnesses": {
    "studio": ["studio-agent", "acp", "--stdio"]
  }
}
```

Choose `"harness": "studio"` in the run file. The agent must speak [ACP](https://agentclientprotocol.com/) over standard input and output and provide its own tools. AHA uses the [Python SDK](https://github.com/agentclientprotocol/python-sdk). Geometry sends text and images as ACP content blocks. Minimum Mode and appearance give the agent paths to the native photos, camera data and Blender workspace. Those agents must be able to open the files themselves.

## Permissions

Use trusted agents, inputs and scripts. Run under a restricted OS account or inside a dedicated environment if filesystem isolation matters. ACP permission messages only cover actions the harness asks AHA to approve.

- Native Codex runs with `--sandbox danger-full-access`. A working directory does not confine access.
- ACP geometry with local tools, Minimum Mode, anomaly repair and multi-room partitioning allow one-time tool requests, including local commands.
- ACP direct appearance requests a writable workspace. AHA can approve reads, searches and edits whose reported paths stay inside that workspace. It declines prompts for unrestricted shell commands. Choose a harness that can already run the required commands within its own workspace policy.
- A read-only decision grants no tool requests. AHA never selects a permanent approval. A denied operation interrupts the run.

## Token accounting

For ACP, set a positive integer `token_budget` on `minimum`, `geometry` or `appearance`. Omit it for ordinary parallel execution. AHA uses the total reported by the agent after each turn. A turn can contain many tool calls and exceed the remaining allowance. An over-budget answer is withheld from validation. Missing usage is reported as unknown and stops a budgeted stage. Context occupancy is used for conversation rotation only.

Both Minimum rounds share their allowance. Geometry shares one ledger across inventory, shell, controller and workers. A configured geometry limit serializes model turns so two workers cannot spend the same remaining allowance. Their Blender work can still overlap. See `geometry/token_budget.json` for confirmed spend or an interrupted turn. Appearance has a separate allowance. For the existing USD `geometry.model_budget`, use native Codex for every geometry role. The token limit requires ACP throughout the budgeted stage. Mixed native and ACP geometry works without a shared budget.

The provider may count tokens that the agent omits from ACP usage, including context compaction. Treat the limit as a checkpoint between turns. Use the provider's own controls if you need a hard spending limit.

## Recovery and migration

Reuse the same configuration and output directory after an ordinary partial stop. AHA checks saved bindings, reuses verified results and restores an ACP session when supported. When a session cannot be restored because the agent lacks support or the ID is gone, AHA sends saved scene context to a new session. A failed turn can have changed files even if no answer was received. Inspect its log and artifacts before authorizing a retry. In particular, `Thread.resume_failed(name)` is an explicit recovery operation for a failed or interrupted decision after its producer has stopped.

Inspect `thread.json` for the local harness name, the per-turn prompt, `*.jsonl`, `*.progress.json` and `agent.stderr.log` in the affected conversation directory. The shareable `tools/profile_run.py` report groups harnesses by numeric ID to keep user-selected names private. AHA archives unfinished Minimum and appearance work separately from new attempts. If usage is unconfirmed with a budget enabled, reconcile it before allocating a new run. External tool effects cannot be guaranteed to occur exactly once.

Use a fresh output directory when changing harnesses, commands or models. Native and ACP recordings use different formats. Replay each fixture with the transport that recorded it.
