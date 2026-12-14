from __future__ import annotations

import queue
import subprocess
import threading
import time

from pathlib import Path


class USIProcess:
    def __init__(
        self,
        executable: str | Path,
        *,
        cwd: str | Path | None = None,
        options: dict[str, str | int] | None = None,
        timeout: float = 120.0,
    ):
        self.executable = Path(executable).resolve()
        self.cwd = cwd
        self.options = options or {}
        self.timeout = timeout

        self.process = None
        self.output_queue = queue.Queue()
        self.reader = None

        self._lock = threading.RLock()

    def _read_stdout(self, process, output_queue):
        try:
            for line in process.stdout:
                output_queue.put(line.rstrip("\r\n"))
        finally:
            output_queue.put(None)

    def start(self):
        with self._lock:
            if self.process is not None:
                raise RuntimeError(
                    "Engine already started"
                )

            if not self.executable.is_file():
                raise FileNotFoundError(
                    self.executable
                )

            self.output_queue = queue.Queue()

            self.process = subprocess.Popen(
                [str(self.executable)],
                cwd=self.cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            self.reader = threading.Thread(
                target=self._read_stdout,
                args=(
                    self.process,
                    self.output_queue,
                ),
                daemon=True,
            )

            self.reader.start()

            try:
                self.send("usi")
                self.read_until("usiok")

                for name, value in self.options.items():
                    self.send(
                        f"setoption name {name} "
                        f"value {value}"
                    )

                self.send("isready")
                self.read_until("readyok")

            except Exception:
                self.close()
                raise

        return self

    def send(self, command: str):
        if "\n" in command or "\r" in command:
            raise ValueError("Invalid USI command")

        if (
            self.process is None
            or self.process.poll() is not None
        ):
            raise RuntimeError(
                "Engine is not running"
            )

        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _read_line(self, deadline: float) -> str:
        remaining = deadline - time.monotonic()

        if remaining <= 0:
            raise TimeoutError(
                "USI response timeout"
            )

        try:
            line = self.output_queue.get(
                timeout=remaining
            )
        except queue.Empty:
            raise TimeoutError(
                "USI response timeout"
            ) from None

        if line is None:
            raise RuntimeError(
                "Engine terminated unexpectedly"
            )

        if (
            "Error!" in line
            or line.startswith("No such option:")
        ):
            raise RuntimeError(line)

        return line

    def read_until(self, marker: str) -> list[str]:
        deadline = time.monotonic() + self.timeout
        lines = []

        while True:
            line = self._read_line(deadline)
            lines.append(line)

            if line == marker:
                return lines

    def evaluate_terms(
        self,
        position_command: str,
        evaluator: str,
    ) -> list[str]:

        if not position_command.startswith(
            "position "
        ):
            raise ValueError(
                "Expected USI position command"
            )

        with self._lock:
            try:
                self.send(position_command)
                self.send("evalterms")

                self.read_until(
                    f"ANALYSIS_BEGIN {evaluator}"
                )

                lines = self.read_until(
                    "ANALYSIS_END"
                )

                return lines[:-1]

            except Exception:
                # 通信が途中で失敗した場合は
                # 応答の混在を防ぐため終了する
                self.close()
                raise

    def close(self):
        with self._lock:
            process = self.process

            if process is None:
                return

            try:
                if process.poll() is None:
                    try:
                        process.stdin.write("quit\n")
                        process.stdin.flush()
                    except (BrokenPipeError, OSError):
                        pass

                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

            finally:
                process.stdin.close()

                if self.reader is not None:
                    self.reader.join(timeout=2)

                process.stdout.close()

                self.process = None
                self.reader = None

    def __enter__(self):
        return self.start()

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()
