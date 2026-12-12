"""One worker owns the accelerator. Pollers only access protected job metadata."""
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
import logging
import secrets
from threading import Condition, Event, Thread
from time import monotonic

from . import FPS
from .engine import GenerationError
from .protocol import MotionRequest

LOG = logging.getLogger(__name__)
TERMINAL = {"done", "failed", "cancelled"}


class Busy(Exception):
    pass


class Cancelled(Exception):
    pass


@dataclass
class Job:
    request: MotionRequest | None
    seed: int
    frames: int
    total: int
    id: str = field(default_factory=lambda: secrets.token_hex(16))
    status: str = "queued"
    phase: str = "queued"
    step: int = 0
    error: str | None = None
    cancel_requested: bool = False
    started: float | None = None
    finished: float | None = None
    result: object = None
    on_finish: Callable | None = None

    def view(self):
        return {
            "id": self.id, "status": self.status, "phase": self.phase,
            "progress": 1.0 if self.status == "done" else self.step / (self.total + 1),
            "step": self.step, "total": self.total, "seed": self.seed,
            "frames": self.frames, "fps": FPS, "error": self.error,
            "cancel_requested": self.cancel_requested,
            "elapsed_seconds": round((self.finished or monotonic()) - self.started, 4)
            if self.started is not None else 0.0,
        }


class JobQueue:
    def __init__(self, engine, *, capacity=8, retained=16, ttl=900):
        self.engine = engine
        self.capacity, self.retained, self.ttl = capacity, retained, ttl
        self.lock = Condition()
        self.jobs: dict[str, Job] = {}
        self.pending = deque()
        self.running = None
        self.closed = False
        self.ready = Event()
        self.worker = Thread(target=self._work, name="kimodo-worker", daemon=True)

    def start(self):
        self.worker.start()
        self.ready.wait()

    def stop(self):
        with self.lock:
            self.closed = True
            if self.running is not None:
                self.running.cancel_requested = True
            self.lock.notify_all()
        self.worker.join()

    def _prune(self):
        now = monotonic()
        completed = sorted(
            (j for j in self.jobs.values() if j.finished is not None),
            key=lambda j: j.finished, reverse=True,
        )
        for i, job in enumerate(completed):
            if i >= self.retained or now - job.finished >= self.ttl:
                self.jobs.pop(job.id)

    def submit(self, request, *, on_finish=None):
        with self.lock:
            self._prune()
            if self.closed or len(self.pending) >= self.capacity:
                raise Busy
            if request.seed is None:
                request = request.model_copy(update={"seed": secrets.randbits(32)})
            job = Job(request, request.seed, request.frames, request.steps, on_finish=on_finish)
            self.jobs[job.id] = job
            self.pending.append(job)
            self.lock.notify()
            return job.view()

    def lookup(self, key):
        with self.lock:
            self._prune()
            job = self.jobs[key]
            return job.view(), job.result

    def delete(self, key):
        with self.lock:
            self._prune()
            job = self.jobs[key]
            if job.status in TERMINAL:
                self.jobs.pop(key)
                return None
            job.cancel_requested = True
            if job.status == "queued":
                self.pending.remove(job)
                self._finish(job, "cancelled")
            return job.view()

    def info(self):
        with self.lock:
            return {
                "queued": len(self.pending), "running": self.running is not None,
                "capacity": self.capacity, "retained": self.retained, "ttl_seconds": self.ttl,
            }

    def _report(self, job, phase, step):
        with self.lock:
            if job.cancel_requested:
                raise Cancelled
            job.phase, job.step = phase, step

    def _finish(self, job, status, result=None, error=None):
        job.status = job.phase = status
        job.request = None
        job.finished = monotonic()
        job.result, job.error = result, error
        if job.on_finish is not None:
            notify, job.on_finish = job.on_finish, None
            try:
                notify()
            except RuntimeError:
                # The client event loop may already be closed during shutdown.
                pass
        self._prune()

    def _work(self):
        try:
            self.engine.initialize()
        except Exception as exc:
            LOG.error("Accelerator initialization failed (%s)", type(exc).__name__)
        finally:
            self.ready.set()
        while True:
            with self.lock:
                self._prune()
                if self.closed:
                    return
                if not self.pending:
                    self.lock.wait(timeout=min(30, self.ttl))
                    continue
                job = self.running = self.pending.popleft()
                job.status, job.phase, job.started = "running", "loading", monotonic()
            result = error = None
            try:
                result = self.engine.generate(job.request, partial(self._report, job))
            except Cancelled:
                pass
            except GenerationError as exc:
                error = str(exc)
            except Exception as exc:
                LOG.error("Generation failed in %s (%s)", job.phase, type(exc).__name__)
                error = f"Generation failed during {job.phase} ({type(exc).__name__})"
            with self.lock:
                self.running = None
                if job.cancel_requested:
                    self._finish(job, "cancelled")
                elif error:
                    self._finish(job, "failed", error=error)
                else:
                    self._finish(job, "done", result=result)
                result = None
