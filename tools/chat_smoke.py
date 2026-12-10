#!/usr/bin/env python3
"""Opt-in Linux PTY smoke test of the embedded chat UI with real model weights.

Usage: python3 tools/chat_smoke.py BINARY MODEL_DIRECTORY
No third-party Python dependencies. Logs are written only under target/.
"""

import codecs
import errno
import fcntl
import json
import os
from pathlib import Path
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time
import unicodedata


class Screen:
    """Small VT screen reader for the cursor/erase sequences used by Ratatui."""

    def __init__(self):
        self.cells = [[" "] * 120 for _ in range(40)]
        self.row = self.col = 0
        self.pending = ""

    def feed(self, text):
        text = self.pending + text
        self.pending = ""
        i = 0
        while i < len(text):
            c = text[i]
            if c == "\x1b":
                match = re.match(r"\x1b\[([0-9;?]*)([ -/]*)([@-~])", text[i:])
                if match:
                    values = [int(x or "0") for x in match[1].lstrip("?").split(";")]
                    first = values[0]
                    command = match[3]
                    if command in "Hf":
                        self.row = max(0, first - 1)
                        self.col = max(0, (values[1] if len(values) > 1 else 1) - 1)
                    elif command == "G":
                        self.col = max(0, first - 1)
                    elif command == "A":
                        self.row = max(0, self.row - (first or 1))
                    elif command == "B":
                        self.row += first or 1
                    elif command == "C":
                        self.col += first or 1
                    elif command == "D":
                        self.col = max(0, self.col - (first or 1))
                    elif command == "J" and first in (2, 3):
                        self.cells = [[" "] * 120 for _ in range(40)]
                    elif command == "K" and self.row < 40:
                        self.cells[self.row][self.col:] = [" "] * (120 - self.col)
                    i += len(match[0])
                    continue
                if i + 1 == len(text) or text[i + 1] == "[":
                    self.pending = text[i:]
                    break
                i += 2
                continue
            if c == "\r":
                self.col = 0
            elif c == "\n":
                self.row += 1
            elif not unicodedata.category(c).startswith("C"):
                width = 0 if unicodedata.combining(c) else (2 if unicodedata.east_asian_width(c) in "WF" else 1)
                if self.row < 40 and self.col < 120 and width:
                    self.cells[self.row][self.col] = c
                    if width == 2 and self.col + 1 < 120:
                        self.cells[self.row][self.col + 1] = ""
                self.col += width
            i += 1

    def text(self):
        return "\n".join("".join(row).rstrip() for row in self.cells)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    binary = str(Path(sys.argv[1]).resolve())
    model = str(Path(sys.argv[2]).resolve())
    master, slave = pty.openpty()
    fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    before = termios.tcgetattr(slave)

    def controlling_terminal():
        os.setsid()
        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

    process = subprocess.Popen(
        [binary, "--model", model, "--cpu", "optimized", "--threads", "4",
         "--context", "512", "--max-new-tokens", "24", "--system",
         "You are a helpful assistant. Answer briefly."],
        stdin=slave, stdout=slave, stderr=slave, preexec_fn=controlling_terminal,
        env={**os.environ, "TERM": "xterm-256color"},
    )
    screen = Screen()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    raw = bytearray()
    captures = {}

    def pump(timeout=0.05):
        if select.select([master], [], [], timeout)[0]:
            try:
                data = os.read(master, 65536)
            except OSError as error:
                if error.errno == errno.EIO:
                    return
                raise
            raw.extend(data)
            screen.feed(decoder.decode(data))

    def wait_for(predicate, label, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            pump()
            text = screen.text()
            if predicate(text):
                captures[label] = text
                return
            if process.poll() is not None:
                raise AssertionError(f"Process exited during {label}: {process.returncode}\n{text}")
            if "Error:" in text or "infen: " in text:
                raise AssertionError(f"Chat failed during {label}\n{text}")
        raise AssertionError(f"Timed out during {label}\n{screen.text()}")

    def send(text):
        os.write(master, text.encode())

    def finished(text):
        return "tokens ·" in text and ("stop token" in text or "maximum new tokens" in text)

    try:
        wait_for(lambda t: "CPU Optimized" in t, "loaded")
        # Bracketed paste must edit the input without immediately submitting it.
        send("\x1b[200~My name is Ada.\nSay hello briefly.\x1b[201~")
        wait_for(lambda t: "Say hello briefly." in t, "paste")
        assert "Preparing reply" not in screen.text()
        send("\r")
        wait_for(finished, "first_reply")
        assert "Ada" in screen.text()
        send("What is my name?\r")
        wait_for(lambda t: "Reading" in t or "Replying" in t, "second_started")
        wait_for(finished, "second_reply")
        # The displayed first answer is not sufficient: inspect the last reply.
        last_reply = screen.text().rsplit("infen\n", 1)[-1]
        assert "Ada" in last_reply, last_reply
        send("Count from 1 to 100.\r")
        wait_for(lambda t: "Replying" in t, "third_started")
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        os.kill(process.pid, signal.SIGWINCH)
        send("\x1b")
        wait_for(lambda t: "Cancelled" in t, "cancelled_and_resized")
        send("/new\r")
        wait_for(lambda t: "New conversation" in t, "reset")
        assert "My name is Ada" not in screen.text()
        send("/quit\r")
        process.wait(timeout=10)
        pump()
        assert process.returncode == 0, process.returncode
        after = termios.tcgetattr(slave)
        assert after == before, "Terminal settings were not restored"
        assert b"\x1b[?1049l" in raw, "Alternate screen was not restored"
        print("PASS: real-model replies, history, multiline paste, cancellation, resize, reset, exit, terminal restoration")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        Path("target").mkdir(exist_ok=True)
        Path("target/chat-smoke.raw").write_bytes(raw)
        Path("target/chat-smoke-screens.json").write_text(json.dumps(captures, ensure_ascii=False, indent=2))
        os.close(master)
        os.close(slave)


if __name__ == "__main__":
    main()
