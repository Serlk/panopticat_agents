"""Read only the built-in /usage screen in an empty, short-lived CLI sandbox."""

import json
import os
import pty
import re
import select
import subprocess
import termios
import time

PERIODS = {"5h": "five_hours", "Weekly": "week", "Monthly": "month"}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
ROW = re.compile(
    r"\b(5h|Weekly|Monthly) limit[ ░▒▓█▏▎▍▌▋▊▉]{1,64}(\d{1,3})% used\s+resets in ((?:\d{1,3}[dhms] *){1,4})"
)


def windows(text):
    if "Plan usage" not in text:
        return []
    found = {}
    for period, percent, reset in ROW.findall(text.split("Plan usage")[-1]):
        seconds = sum(
            int(x) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
            for x, unit in re.findall(r"(\d+)([dhms])", reset)
        )
        if not 0 < seconds <= 366 * 86400 or int(percent) > 100 or period in found:
            return []
        found[period] = {
            "period": PERIODS[period],
            "remaining": 100 - int(percent),
            "seconds": seconds,
        }
    return list(found.values())


def screen(fd, seconds, ready, settle=False):
    end = time.monotonic() + seconds
    raw = bytearray()
    while (left := end - time.monotonic()) > 0 and select.select([fd], [], [], left)[0]:
        chunk = os.read(fd, 65536)
        if not chunk or len(raw) + len(chunk) > 262144:
            break
        raw.extend(chunk)
        text = ANSI.sub("", raw.decode(errors="replace"))
        if ready(text) and (not settle or not select.select([fd], [], [], 0.35)[0]):
            return text
    raise ValueError("unrecognized screen")


def usage():
    # Unsupported versions must never receive keyboard input.
    if (
        subprocess.check_output(["/kimi", "--version"], timeout=4, stderr=-3).strip()
        != b"2.11.0"
    ):
        return []
    master, slave = pty.openpty()
    termios.tcsetwinsize(slave, (46, 140))
    p = subprocess.Popen(
        ["/kimi"],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        start_new_session=True,
        env={**os.environ, "TERM": "xterm-256color"},
    )
    os.close(slave)
    try:
        # The only directory here is the newly created, empty /work tmpfs.
        screen(master, 5, lambda s: "Trust" in s and "/work" in s and "Enter" in s)
        os.write(master, b"\r")
        screen(
            master,
            5,
            lambda s: (
                "Kimi Code" in s
                and "/work" in s
                and "context" in s.lower()
                and "Version" in s
            ),
        )
        os.write(master, b"/usage")
        screen(
            master,
            3,
            lambda s: "/usage" in s and "quota" in s.lower() and "token" in s.lower(),
        )
        os.write(master, b"\r")
        text = screen(master, 8, lambda s: bool(windows(s)), settle=True)
        return windows(text)
    finally:
        os.close(master)
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(1)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


if __name__ == "__main__":
    try:
        print(json.dumps(usage()))
    except (OSError, ValueError, subprocess.SubprocessError):
        raise SystemExit(1) from None
