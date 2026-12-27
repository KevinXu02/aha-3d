"""One-shot agent jobs for input preparation, Minimum Mode and direct appearance."""

import json
import time
from contextlib import closing
from tempfile import TemporaryDirectory

from aha3d import owned_process
from aha3d.oss_config import DEFAULT_HARNESS, DEFAULT_HARNESSES

from .budget import check_usage, sum_usage


def command(config, report):
    """Use the same executable for a preview and for its actual job."""
    name = config.get("harness", DEFAULT_HARNESS)
    runtime = config["runtime"]
    if name != "native":
        return runtime.get("harnesses", DEFAULT_HARNESSES)[name]
    flags = [
        "codex",
        "exec",
        "--skip-git-repo-check",
        "--model",
        config["model"],
        "-c",
        "model_reasoning_effort=" + json.dumps(config.get("reasoning_effort", "high")),
        "-c",
        "project_doc_max_bytes=0",
    ]
    if (config.get("service_tier") or runtime.get("service_tier")) == "fast":
        flags += ["-c", 'service_tier="fast"']
    return [*flags, "--sandbox", "danger-full-access", "--json", "--output-last-message", str(report), "-"]


def native_usage(logs):
    from aha3d.core.token_usage import run_usage

    from .decision import events, turn_usage

    try:
        usage = run_usage(logs)
        if usage.get("calls"):
            return usage
    except (OSError, ValueError):
        pass
    return turn_usage(event for log in logs for event in events(log))


def probe(name, runtime_config):
    """Inspect a disposable session without sending a prompt or scene data."""
    from .acp_session import Session, _choices

    config = dict(harness=name, runtime=runtime_config)
    with TemporaryDirectory() as cwd, closing(Session(config, cwd, {}, "read", cwd).start()) as agent:
        caps = agent.capabilities
        sessions = caps.session_capabilities
        model = agent._option("model")
        effort = agent._option("thought_level")
        return dict(
            images=bool(getattr(caps.prompt_capabilities, "image", False)),
            restore=bool(caps.load_session or sessions and sessions.resume is not None),
            model=model.current_value if model else None,
            models=_choices(model) if model else set(),
            efforts=sorted(_choices(effort)) if effort else [],
        )


def run_job(config, prompt, *, cwd, env, log, report, writable, timeout=None, readable=()):
    """Run one independent job. The caller verifies the resulting scene or data."""
    if config.get("harness", DEFAULT_HARNESS) == "native":
        receipt = owned_process.run(
            command(config, report), log, cwd=cwd, env=env, timeout=timeout, prompt=prompt
        )
        if receipt["returncode"]:
            raise RuntimeError(f"Codex exited with {receipt['returncode']}. See {log}")
        return native_usage([log])

    from .acp_session import Session

    started = time.monotonic()
    session = Session(config, cwd, env, writable, log.parent, readable=readable)
    startup_timeout = min(120, timeout) if timeout is not None else 120
    with closing(session.start(timeout=startup_timeout)):
        attempt = {}
        remaining = timeout - (time.monotonic() - started) if timeout is not None else None
        answer = session.turn(
            prompt,
            [],
            schema=None,
            model=config.get("model"),
            effort=config.get("reasoning_effort", "high"),
            timeout=remaining,
            log=log,
            attempt=attempt,
            guard=None,
        )
        report.write_text(answer)
        check_usage(attempt["usage"], config.get("token_budget"))
        return sum_usage([attempt["usage"]])
