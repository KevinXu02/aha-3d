"""Request liveness and tool intervals. Keep prompt text and reasoning out of progress files."""

import json
import os
import time
from collections import Counter
from pathlib import Path

from aha3d.io import now, write


class Progress:
    def __init__(self, log, session_id, attempt):
        self.log = log
        self.path = log.with_suffix(".progress.json")
        self.attempt = attempt
        self.start = self.last_activity = time.monotonic()
        self.last_write = 0
        self.tools = {}
        self.intervals = []
        self.counts = Counter()
        self.timing = dict(started_mono=self.start, started_unix=time.time(), pid=os.getpid())
        boot = Path("/proc/sys/kernel/random/boot_id")
        if boot.exists():
            self.timing["boot_id"] = boot.read_text().strip()
        self.state = dict(thread_id=session_id, event_count=0, status="running", started_at=now())
        attempt["progress"] = str(self.path)
        self.record("start", **self.state)

    def record(self, kind, **fields):
        with self.log.open("a") as stream:
            print(json.dumps(dict(type=kind, at=now(), **fields)), file=stream)

    def event(self, update):
        kind = update.session_update
        self.last_activity = time.monotonic()
        elapsed = self.last_activity - self.start
        self.state.update(last_event=kind, last_event_at=now(), event_count=self.state["event_count"] + 1)
        self.timing.setdefault("first_event_s", elapsed)
        if kind in ("agent_message_chunk", "agent_thought_chunk"):
            self.timing.setdefault("first_output_s", elapsed)
        if kind == "agent_message_chunk":
            self.timing.setdefault("first_text_delta_s", elapsed)
        if kind in ("tool_call", "tool_call_update"):
            key = update.tool_call_id
            status = update.status
            self.record(kind, id=key, status=status, tool=update.kind)
            if status in ("completed", "failed", "cancelled"):
                tool = self.tools.pop(key, update.kind)
                self.counts[tool] += 1
                if not self.tools and hasattr(self, "busy_since"):
                    self.intervals.append([self.busy_since, self.last_activity])
                    del self.busy_since
            elif key not in self.tools:
                if not self.tools:
                    self.busy_since = self.last_activity
                self.tools[key] = update.kind
        if kind == "usage_update":
            # Context occupancy is not a token bill.
            self.attempt["context_tokens"] = update.used
            self.record(kind, used=update.used, size=update.size)
        if kind == "compaction_update" and update.status == "completed":
            self.attempt["context_compactions"] = self.attempt.get("context_compactions", 0) + 1
        if self.last_activity - self.last_write >= 5:
            self.flush()

    def flush(self):
        self.last_write = time.monotonic()
        write(self.path, self.state)

    def finish(self):
        end = time.monotonic()
        if self.tools:
            self.intervals.append([self.busy_since, end])
        total = end - self.start
        busy = sum(stop - start for start, stop in self.intervals)
        self.timing.update(
            ended_mono=end,
            ended_unix=time.time(),
            total_s=total,
            tool_wall_s=busy,
            non_tool_wall_s=total - busy,
            tool_intervals=self.intervals,
            tool_intervals_truncated=False,
            command_count=self.counts["execute"],
            other_tool_count=sum(self.counts.values()) - self.counts["execute"],
            unfinished_tool_count=len(self.tools),
        )
        self.attempt["timing"] = self.timing
        status = "completed" if self.attempt.get("completed") else "failed"
        self.state.update(
            status=status, finished_at=now(), timing=self.timing, usage=self.attempt.get("usage")
        )
        self.flush()
