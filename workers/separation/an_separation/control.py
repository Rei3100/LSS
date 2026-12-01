from threading import Lock


class Cancelled(Exception):
    """The job was cancelled before publication."""


class JobControl:
    def __init__(self):
        self._lock = Lock()
        self._cancelled = False
        self._committed = False

    def cancel(self):
        with self._lock:
            if not self._committed:
                self._cancelled = True

    def checkpoint(self):
        with self._lock:
            if self._cancelled:
                raise Cancelled

    def commit(self, publish):
        with self._lock:
            if self._cancelled:
                raise Cancelled
            publish()
            self._committed = True
