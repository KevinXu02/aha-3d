# AHA-3D Contributor & Agent Contract

This document defines the engineering standards and operating guidelines for contributors and coding agents working in this repository.

## Engineering Principles

- **Use the simplest implementation.** Choose the minimum clean change that fulfills the request.
- **No backward-compatibility shims.** Do not add legacy wrappers, fallback aliases, or dead code paths unless explicitly requested.
- **No unnecessary checks or gates.** Avoid redundant validation, content hashing, or workflow prerequisites. If a new gate is genuinely needed, explain why before adding it.
- **Explain unrequested changes.** Explicitly call out any behavior or detail changed beyond the user's request.
- **Preserve inputs.** Never overwrite source videos, prepared Pi3X bundles, or saved input `.blend` files; always write outputs to distinct run directories.

## Guiding Users Through Reconstruction Setup

When a user asks to configure AHA-3D on their machine or launch a reconstruction run, follow [.agents/skills/aha3d-reconstruct/SKILL.md](.agents/skills/aha3d-reconstruct/SKILL.md):

1. Check for `configs/runtime.local.json`; if absent or incomplete, collect machine-specific paths (Blender, GPU index, optional Pi3X/SAM3) and generate it with `aha3d init` — never hardcode paths from another machine.
2. Scaffold or update a per-scene `run.json` based on `configs/run.example.json`.
3. Validate with `aha3d check-config --config <run.json>` and preview with `aha3d run --config <run.json> --dry-run` before running expensive stages.

## Development

- Keep all machine-local paths in `configs/runtime.local.json` (git-ignored) or environment variables (`${ENV_VAR}`). Never commit machine-specific paths, checkpoints, or run outputs.
- Write all new documentation, code, and filenames in English.
- The unit test suite is archived separately on the `oss/tests` branch and omitted from this release branch.
- Respect third-party license boundaries documented in [LICENSE](LICENSE), [DISTRIBUTION.md](DISTRIBUTION.md), and [THIRD_PARTY.md](THIRD_PARTY.md).
