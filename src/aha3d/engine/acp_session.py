"""One local ACP connection per conversation, shared by decisions and Blender jobs."""

import asyncio
import logging
import mimetypes
import os
import signal
import time
from base64 import b64encode
from concurrent.futures import CancelledError
from contextlib import suppress
from pathlib import Path
from threading import get_ident

from aha3d import owned_process, runtime
from aha3d.oss_config import DEFAULT_HARNESSES

from .acp_progress import Progress
from .decision import (
    AuthenticationRequired,
    CapacityError,
    DecisionError,
    OutputGuardError,
    PermissionDenied,
    StartupError,
)

try:
    import acp
    from acp import schema as protocol
except ModuleNotFoundError as error:
    if error.name != "acp":
        raise
    raise DecisionError('ACP requires the optional SDK. Run pip install -e ".[pipeline,acp]"') from error


def _usage(report):
    if report is None:
        return dict(calls=1)
    # Some agents report input net of cache reads and writes. Only combine
    # them if the supplied total confirms that they are disjoint.
    inputs = report.input_tokens
    cached = (report.cached_read_tokens or 0) + (report.cached_write_tokens or 0)
    if report.total_tokens == inputs + cached + report.output_tokens:
        inputs += cached
    result = dict(
        calls=1, input_tokens=inputs, output_tokens=report.output_tokens, total_tokens=report.total_tokens
    )
    if report.cached_read_tokens is not None:
        result["cached_input_tokens"] = report.cached_read_tokens
        if report.cached_read_tokens <= inputs:
            result["uncached_input_tokens"] = inputs - report.cached_read_tokens
    if report.thought_tokens is not None:
        result["reasoning_output_tokens"] = report.thought_tokens
    return result


def _choices(option):
    return {item.value for group in option.options for item in getattr(group, "options", [group])}


class Session(acp.Client):
    """Drive the async SDK from AHA's synchronous, multi-turn reconstruction loop."""

    def __init__(self, config, cwd, env, writable, directory, *, readable=()):
        self.name = config["harness"]
        commands = config.get("runtime", {}).get("harnesses", DEFAULT_HARNESSES)
        if self.name not in commands:
            raise DecisionError(f"No ACP command configured for {self.name!r}")
        self.command = commands[self.name]
        self.tier = config.get("service_tier") or config.get("runtime", {}).get("service_tier")
        self.cwd = Path(cwd).resolve()
        self.readable = {Path(path).resolve() for path in readable}
        self.env = dict(os.environ, **env)
        self.writable = writable
        self.stderr = Path(directory) / "agent.stderr.log"
        self.runner = asyncio.Runner()
        self.process = self.connection = self.session_id = None
        self.restored = False
        self.progress = None
        self.options = []
        self.applied = {}

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        # A request is scoped to this operation. Never grant a permanent permission.
        active = self.progress is not None and session_id == self.session_id and not self.failure
        allowed = self.writable == "full"
        if self.writable == "workspace" and tool_call.locations and tool_call.kind in ("read", "search", "edit"):
            def permitted(location):
                if not location.path.strip():
                    return False
                path = (self.cwd / location.path).resolve()
                if path.is_relative_to(self.cwd):
                    return True
                return tool_call.kind != "edit" and any(p in self.readable for p in (path, *path.parents))

            allowed = all(permitted(item) for item in tool_call.locations)
        once = next((item for item in options if item.kind == "allow_once"), None)
        if active and allowed and once:
            outcome = protocol.AllowedOutcome(option_id=once.option_id)
        else:
            outcome = protocol.DeniedOutcome()
            if active:
                self.failure = PermissionDenied(
                    f"{self.name} requested a disallowed {tool_call.kind} operation"
                )
        return protocol.RequestPermissionResponse(outcome=outcome)

    async def session_update(self, session_id, update, **kwargs):
        # Ignore replayed history during load, thoughts and other sessions' text.
        if session_id != self.session_id or self.progress is None or self.failure:
            return
        self.progress.event(update)
        if isinstance(update, protocol.ConfigOptionUpdate):
            self.options = update.config_options
        elif isinstance(update, protocol.ToolCallStart):
            self.after_tool = True
        elif isinstance(update, protocol.AgentMessageChunk) and isinstance(
            update.content, protocol.TextContentBlock
        ):
            if self.after_tool or (update.message_id and update.message_id != self.message_id):
                self.chunks.clear()
            self.message_id, self.after_tool = update.message_id, False
            text = update.content.text
            if self.guard and (reason := self.guard.feed(text, self.message_id)):
                self.failure = OutputGuardError(reason)
            else:
                self.chunks.append(text)

    def _option(self, category):
        return next(
            (
                item
                for item in self.options
                if isinstance(item, protocol.SessionConfigOptionSelect)
                and (item.category or item.id) == category
            ),
            None,
        )

    async def _select(self, category, value, *, required=False):
        option = self._option(category)
        if value is not None and option and value in _choices(option):
            if option.current_value != value:
                response = await self.connection.set_config_option(
                    session_id=self.session_id, config_id=option.id, value=value
                )
                self.options = response.config_options
                option = self._option(category)
        current = option.current_value if option else None
        if required and value is not None and current != value:
            raise DecisionError(
                f"{self.name} does not advertise {category} {value!r}. "
                "Use an advertised ID or omit the setting."
            )
        self.applied[category] = current

    async def _connect(self, previous):
        # The SDK's spawn helper cannot pass the existing GPU lease or create a
        # process group. Use its standard stream client with our Linux launcher.
        with self.stderr.open("a") as errors:
            self.process = await asyncio.create_subprocess_exec(
                *owned_process.parent_bound_command(self.command, signal.SIGKILL),
                cwd=self.cwd,
                env=self.env,
                start_new_session=True,
                pass_fds=runtime.gpu_lease_fds(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=errors,
                limit=16 << 20,
            )
        self.connection = acp.connect_to_agent(
            self, self.process.stdin, self.process.stdout, use_unstable_protocol=True
        )
        init = await self.connection.initialize(
            protocol_version=acp.PROTOCOL_VERSION, client_capabilities=protocol.ClientCapabilities()
        )
        if init.protocol_version != acp.PROTOCOL_VERSION:
            raise DecisionError(f"{self.name} does not support ACP {acp.PROTOCOL_VERSION}")
        self.capabilities = init.agent_capabilities
        sessions = self.capabilities.session_capabilities
        params = dict(cwd=str(self.cwd), mcp_servers=[])
        session = None
        if previous:
            try:
                if sessions and sessions.resume is not None:
                    session = await self.connection.resume_session(session_id=previous, **params)
                elif self.capabilities.load_session:
                    session = await self.connection.load_session(session_id=previous, **params)
            except acp.RequestError as error:
                if error.code not in (-32002, -32601):
                    raise
        if session is None:
            session = await self.connection.new_session(**params)
            self.session_id = session.session_id
        else:
            self.session_id = previous
            self.restored = True
        self.options = session.config_options or []
        mode = {"workspace": "workspace-write", "read": "read-only", "full": "agent-full-access"}[
            self.writable
        ]
        await self._select("mode", mode)

    def alive(self):
        return self.process is not None and self.process.returncode is None

    def start(self, previous=None, timeout=120):
        try:
            self._run(self._connect(previous), timeout, starting=True)
        except BaseException:
            self.close()
            raise
        return self

    def _run(self, operation, timeout, *, starting=False):
        async def run():
            async with asyncio.timeout(owned_process.capped(timeout)):
                return await operation

        # Some adapters send draft notifications ahead of the SDK. Keep a
        # diagnostic without printing a traceback for an optional notification.
        # Scope the filter to this session. Requests and other errors pass through.
        owner = get_ident()

        def keep_message(record):
            error = record.exc_info and record.exc_info[1]
            if (
                record.thread == owner
                and isinstance(error, acp.RequestError)
                and error.code == -32601
                and "notification" in record.getMessage()
            ):
                with self.stderr.open("a") as log:
                    print("Unsupported ACP notification:", error.data, file=log)
                return False
            return True

        logger = logging.getLogger("acp.connection")
        loop = self.runner.get_loop()
        task = loop.create_task(run())
        logger.addFilter(keep_message)
        try:
            with owned_process.interruptible_signals():
                return loop.run_until_complete(task)
        except owned_process.ProcessInterrupted:
            # Give the active prompt a chance to send session/cancel before
            # the outer cleanup closes the connection and reaps the group.
            task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                loop.run_until_complete(asyncio.wait([task]))
            raise
        except acp.RequestError as error:
            if error.code == -32800:
                raise CancelledError() from error
            if error.code == -32000:
                raise AuthenticationRequired(f"Authenticate {self.name} before starting AHA") from error
            if (
                self.progress
                and not self.progress.state["event_count"]
                and any(msg in str(error).lower() for msg in ("rate limit", "at capacity", "overloaded"))
            ):
                raise CapacityError(f"{self.name} declined the turn: {error}") from error
            raise DecisionError(f"{self.name} ACP error {error.code}: {error}") from error
        except (OSError, EOFError, asyncio.IncompleteReadError) as error:
            cause = "timed out" if isinstance(error, TimeoutError) else str(error) or "connection closed"
            failure = StartupError if starting else DecisionError
            raise failure(f"{self.name} {cause}. See {self.stderr}") from error
        finally:
            logger.removeFilter(keep_message)

    async def _prompt(self, text, images, model, effort, idle_timeout):
        if images and not getattr(self.capabilities.prompt_capabilities, "image", False):
            raise DecisionError(f"{self.name} does not accept image prompts for this reconstruction")
        await self._select("model", model, required=True)
        await self._select("thought_level", effort)
        # Model selection can change which tiers the agent advertises.
        if self.tier == "fast":
            await self._select("speed", "fast")
        self.progress.attempt["settings"] = self.applied.copy()
        self.progress.record("settings", harness=self.name, **self.applied)
        blocks = [protocol.TextContentBlock(type="text", text=text)]
        for path in images:
            mime = mimetypes.guess_type(str(path))[0] or "image/png"
            blocks.append(
                protocol.ImageContentBlock(
                    type="image", mime_type=mime, data=b64encode(Path(path).read_bytes()).decode("ascii")
                )
            )
        cancel = owned_process.cancel_event.get()
        if cancel and cancel.is_set():
            raise CancelledError()
        self.progress.attempt["submitted"] = True
        task = asyncio.create_task(self.connection.prompt(session_id=self.session_id, prompt=blocks))
        try:
            while not task.done():
                await asyncio.wait([task], timeout=0.2)
                if cancel and cancel.is_set():
                    raise CancelledError()
                if self.failure:
                    raise self.failure
                if idle_timeout and time.monotonic() - self.progress.last_activity > idle_timeout:
                    raise DecisionError(f"No progress from {self.name} for {idle_timeout}s")
            return task.result()
        except BaseException:
            if not task.done():
                with suppress(Exception):
                    async with asyncio.timeout(2):
                        await self.connection.cancel(session_id=self.session_id)
                        await asyncio.wait([task])
            task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await task
            raise

    def turn(self, text, images, *, schema, model, effort, timeout, log, attempt, guard, idle_timeout=None):
        self.chunks, self.guard, self.failure = [], guard, None
        self.message_id, self.after_tool = None, False
        self.progress = Progress(log, self.session_id, attempt)
        try:
            result = self._run(self._prompt(text, images, model, effort, idle_timeout), timeout)
            usage = _usage(result.usage)
            attempt.update(usage=usage, usage_incomplete=result.usage is None, stop_reason=result.stop_reason)
            if self.failure:
                raise self.failure
            if result.stop_reason == "cancelled":
                raise CancelledError()
            if result.stop_reason != "end_turn":
                raise DecisionError(
                    f"{self.name} stopped with {result.stop_reason}. Incomplete output discarded."
                )
            answer = "".join(self.chunks)
            self.progress.record("result", text=answer, usage=usage, stop_reason=result.stop_reason)
            attempt["completed"] = True
            return answer
        except BaseException as error:
            self.progress.record("error", reason=str(error))
            raise
        finally:
            self.progress.finish()
            self.progress = None

    async def _shutdown(self):
        if self.connection:
            sessions = self.capabilities.session_capabilities if self.session_id else None
            if sessions and sessions.close is not None:
                with suppress(Exception):
                    await asyncio.wait_for(self.connection.close_session(self.session_id), 2)
            with suppress(Exception):
                await asyncio.wait_for(self.connection.close(), 2)
        if self.process:
            self.process.stdin.close()
            with suppress(TimeoutError):
                await asyncio.wait_for(self.process.wait(), 1)
            # A helper might outlive the adapter. Reap the entire group before releasing its GPU.
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            await self.process.wait()

    def close(self):
        with owned_process.interruptible_signals(defer=True):
            try:
                self.runner.run(self._shutdown())
            finally:
                self.runner.close()
