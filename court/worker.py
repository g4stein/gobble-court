"""Single-lane FIFO trial worker with per-case event history and SSE pub/sub.

Exactly one trial or appeal runs at a time (the detonation chamber restores the
whole ``gobble-stunt`` sprite, so parallel trials would trample each other).
Every event is sequenced, appended to the case JSON, then published to live
subscribers. A browser that connects late gets the full history first and then
live events; ``Last-Event-ID`` reconnects skip what they already saw.

Events: ``DOCKET_LOADED``, ``CHECKPOINT_CREATED``, ``DETONATING``,
``CHECKPOINT_RESTORED``, ``APIFY_EVIDENCE``, ``PINECONE_PRECEDENT``,
``SYSTEM1_GATE``, ``DELIBERATING``, ``VERDICT_STAMPED``, ``ARCHIVED``,
``DONE`` and ``ERROR``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Literal

from court import trial
from court.trial import ACTIVE_STATUSES, store, utc_now

log = logging.getLogger("court.worker")

TERMINAL_EVENTS = frozenset({"DONE", "ERROR"})
SUBSCRIBER_QUEUE_MAX = 1000
HEARTBEAT_S = 15.0
INTERRUPTED = "interrupted by restart"


@dataclass(slots=True)
class Job:
    case_id: str
    kind: Literal["trial", "appeal"] = "trial"
    rebuttal: str | None = None
    version: int | None = None

    @property
    def label(self) -> str:
        return "trial" if self.kind == "trial" else f"appeal-v{self.version}"


class EventBroker:
    def __init__(self) -> None:
        self._subs: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, case_id: str) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_MAX)
        self._subs.setdefault(case_id, set()).add(queue)
        return queue

    def unsubscribe(self, case_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subs.get(case_id)
        if subs is not None:
            subs.discard(queue)
            if not subs:
                self._subs.pop(case_id, None)

    def publish(self, case_id: str, event: dict[str, Any]) -> None:
        for queue in list(self._subs.get(case_id, ())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                log.warning("worker: dropping event %s for a slow subscriber of %s", event.get("seq"), case_id)

    def subscriber_count(self, case_id: str | None = None) -> int:
        if case_id is not None:
            return len(self._subs.get(case_id, ()))
        return sum(len(s) for s in self._subs.values())


def format_sse(event: dict[str, Any]) -> str:
    # No "event:" line, so a plain EventSource.onmessage receives every type;
    # the event type is inside the JSON payload.
    return f"id: {event['seq']}\ndata: {json.dumps(event, default=str)}\n\n"


class CourtWorker:
    def __init__(self, broker: EventBroker | None = None) -> None:
        self.queue: asyncio.Queue[Job] = asyncio.Queue()
        self.broker = broker or EventBroker()
        self.current: Job | None = None
        self.processed = 0
        self._task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    async def start(self, *, recover: bool = True) -> None:
        if recover:
            self.recover()
        self._task = asyncio.create_task(self._run(), name="gobble-court-worker")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def recover(self) -> None:
        """Re-queue ``queued`` cases; mark cases left ``running`` as interrupted."""
        for record in sorted(store.all(), key=lambda c: c.get("queued_at") or c.get("created_at") or ""):
            case_id = record["case_id"]
            status = record.get("status")
            if status == "running":
                job_label = str(record.get("job") or "trial")
                if job_label.startswith("appeal") and record.get("verdict"):
                    store.update(case_id, status="done", pending_appeal=None, appeal_error=INTERRUPTED)
                else:
                    store.update(case_id, status="error", error=INTERRUPTED)
                self.emit(case_id, "ERROR", {"error": INTERRUPTED}, job_label)
            elif status == "queued":
                pending = record.get("pending_appeal")
                if pending:
                    self.queue.put_nowait(
                        Job(case_id, "appeal", rebuttal=pending.get("rebuttal"), version=pending.get("version"))
                    )
                else:
                    self.queue.put_nowait(Job(case_id, "trial"))

    # ------------------------------------------------------------------ #
    # Submission + status
    # ------------------------------------------------------------------ #
    def submit_trial(self, case_id: str) -> None:
        self.queue.put_nowait(Job(case_id, "trial"))

    def submit_appeal(self, case_id: str, rebuttal: str, version: int) -> None:
        self.queue.put_nowait(Job(case_id, "appeal", rebuttal=rebuttal, version=version))

    @property
    def alive(self) -> bool:
        return self._task is not None and not self._task.done()

    def status(self) -> dict[str, Any]:
        return {
            "pending": self.queue.qsize(),
            "running": self.current.case_id if self.current else None,
            "running_job": self.current.label if self.current else None,
            "processed": self.processed,
            "worker_alive": self.alive,
            "subscribers": self.broker.subscriber_count(),
        }

    async def drain(self) -> None:
        """Wait until every queued job has finished (used by tests and scripts)."""
        await self.queue.join()

    # ------------------------------------------------------------------ #
    # Events
    # ------------------------------------------------------------------ #
    def emit(self, case_id: str, event_type: str, data: dict[str, Any] | None = None, job: str | None = None) -> dict[str, Any] | None:
        event = store.append_event(case_id, event_type, data, job)
        if event is not None:
            self.broker.publish(case_id, event)
        return event

    async def sse_stream(
        self,
        case_id: str,
        *,
        last_event_id: int = 0,
        heartbeat_s: float = HEARTBEAT_S,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[str]:
        queue = self.broker.subscribe(case_id)
        try:
            # Subscribing, snapshotting history and reading status happen with no
            # await in between, so no event can slip through the gap.
            record = store.get(case_id)
            if record is None:
                return
            history = [e for e in list(record.get("events") or []) if int(e.get("seq", 0)) > last_event_id]
            active = record.get("status") in ACTIVE_STATUSES
            last = last_event_id
            yield "retry: 3000\n\n"
            for event in history:
                yield format_sse(event)
                last = int(event["seq"])
            if not active:
                return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=heartbeat_s)
                except asyncio.TimeoutError:
                    if is_disconnected is not None and await is_disconnected():
                        return
                    yield ": keep-alive\n\n"
                    continue
                if int(event["seq"]) <= last:
                    continue
                yield format_sse(event)
                last = int(event["seq"])
                if event["type"] in TERMINAL_EVENTS:
                    return
        finally:
            self.broker.unsubscribe(case_id, queue)

    # ------------------------------------------------------------------ #
    # The single lane
    # ------------------------------------------------------------------ #
    async def _run(self) -> None:
        while True:
            job = await self.queue.get()
            self.current = job
            try:
                await self._process(job)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - one bad case must never kill the worker
                log.exception("worker: unexpected failure processing %s", job)
            finally:
                self.current = None
                self.processed += 1
                self.queue.task_done()

    async def _process(self, job: Job) -> None:
        record = store.get(job.case_id)
        if record is None:
            log.warning("worker: case %s vanished before it ran", job.case_id)
            return
        label = job.label
        fields: dict[str, Any] = {"status": "running", "job": label, "started_at": utc_now()}
        if job.kind == "trial":
            fields["error"] = None
        store.update(job.case_id, **fields)

        def on_event(event: dict[str, Any]) -> None:
            self.emit(job.case_id, event["type"], event.get("data"), label)

        try:
            if job.kind == "trial":
                verdict = await trial.run_trial(job.case_id, on_event)
            else:
                verdict = await trial.run_appeal(job.case_id, job.rebuttal or "", int(job.version or 0), on_event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"[:500]
            log.exception("worker: %s %s failed", label, job.case_id)
            if job.kind == "trial":
                store.update(job.case_id, status="error", error=message, finished_at=utc_now())
            else:
                store.update(job.case_id, status="done", pending_appeal=None, appeal_error=message, finished_at=utc_now())
            self.emit(job.case_id, "ERROR", {"error": message}, label)
            return

        record = store.update(
            job.case_id, status="done", pending_appeal=None, appeal_error=None, finished_at=utc_now()
        )
        self.emit(
            job.case_id,
            "DONE",
            {
                "verdict": verdict.verdict,
                "version": verdict.version,
                "archive": record.get("archive") or {},
                "mugshot_url": record.get("mugshot_url"),
            },
            label,
        )


_worker: CourtWorker | None = None


def get_worker() -> CourtWorker | None:
    return _worker


def set_worker(worker: CourtWorker | None) -> None:
    global _worker
    _worker = worker
