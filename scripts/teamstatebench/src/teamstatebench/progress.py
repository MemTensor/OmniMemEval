"""Progress for parallel timelines, including the independent control tasks."""
from __future__ import annotations

import threading
import time
from collections import Counter


class Progress:
    def __init__(self, selected, previous, controls):
        self.lock = threading.Lock()
        self.controls = controls
        self.remaining = Counter({t["id"]: len(t["tests"]) for t in selected if t["id"] not in previous})
        self.total = sum(len(t["tests"]) for t in selected)
        self.prior = self.total - sum(self.remaining.values())
        self.timelines = len(selected)
        self.complete = len(previous)
        self.new = self.errors = 0
        self.started = time.monotonic()
        self.show("Starting")

    def task(self, timeline, slot, ok):
        with self.lock:
            if ok:
                self.new += 1
                if self.controls:
                    self.remaining[timeline] -= 1
                    self.complete += int(self.remaining[timeline] == 0)
            elif self.controls:
                self.errors += 1
            else:
                return  # The failed timeline is counted by advance(), including write errors.
            self.show(f"{timeline}/{slot}" + ("" if ok else " error"))

    def timeline(self, timeline, ok):
        with self.lock:
            self.complete += int(ok)
            self.errors += int(not ok)
            self.show(timeline + (" complete" if ok else " error"))

    def show(self, event):
        completed = self.prior + self.new
        eta = "--"
        if self.new and not self.errors and completed < self.total:
            estimate = (time.monotonic() - self.started) * (self.total - completed) / self.new
            minutes, seconds = divmod(round(estimate), 60)
            eta = f"~{minutes // 60:d}:{minutes % 60:02d}:{seconds:02d}"
        print(f"Tasks {completed}/{self.total} | Timelines {self.complete}/{self.timelines} | "
              f"Errors {self.errors} | ETA {eta} | {event}", flush=True)
