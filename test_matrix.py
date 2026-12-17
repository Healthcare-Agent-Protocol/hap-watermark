"""Run a matrix of send-only DSSS test calls against an external detector and log everything.

Default matrix (8 calls, 30 s each): initial delay before the first DSSS frame {2, 3} s x interval
between frames {1, 2} s x {silent, spoken} call. "Spoken" = 100% synthesized speech (macOS say)
with the bed following the speech (speech_margin_db=20); "silent" = no speech, bed only.

    uv run python test_matrix.py --to <detector number>                      # real calls (Telnyx env needed)
    uv run python test_matrix.py --to <detector number> --save-dir /tmp/matrix
    uv run python test_matrix.py --fake                                 # same matrix, fake Telnyx + fake detector
    uv run python test_matrix.py --to <detector number> --dry-run             # print the commands only

Each test is appended to --log (default test.log) as it runs: number, description, UTC start/end,
the exact command, exit code, and the call's full output (including one [tx] line per DSSS frame
with UTC times, for matching against the detector's own logs).
"""

import argparse
import itertools
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULE = "=" * 100


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def e164(number: str) -> str:
    digits = re.sub(r"[^\d+]", "", number)
    return digits if digits.startswith("+") else "+" + digits


def git_rev() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True).stdout.split("\n")
        changed = [line[3:] for line in dirty if line.strip()]
        return rev + (f" + uncommitted changes in: {', '.join(changed)}" if changed else "")
    except OSError:
        return "unknown"


def build_tests(a: argparse.Namespace) -> list[dict]:
    tests = []
    for spoken, delay, interval in itertools.product((False, True), a.delays, a.intervals):
        desc = (f"{'spoken' if spoken else 'silent'} call ({'100% say speech, bed follows speech -20 dB' if spoken else 'no speech, bed only'}), "
                f"first DSSS frame after {delay:g} s, {interval:g} s between frames, {a.duration:g} s call, "
                f"payload {a.payload} to {a.to}")
        args = ["--scheme", "dsss", "--send-only", "--to", a.to, "--payload", a.payload, "--duration", f"{a.duration:g}",
                "--opt", f"start_delay_s={delay:g}", "--opt", f"gap_s={interval:g}"]
        if spoken:
            args += ["--speech", "say", "--speech-duty", "1", "--opt", "speech_margin_db=20"]
        slug = f"{'spoken' if spoken else 'silent'}_delay{delay:g}s_interval{interval:g}s"
        tests.append(dict(desc=desc, args=args, slug=slug))
    return tests


def run_test(i: int, n: int, t: dict, a: argparse.Namespace, log) -> int:
    script = ["loopback_test.py", "--testbed"] if a.fake else ["testbed_pstn.py"]
    cmd = [sys.executable, *script, *t["args"]]
    if a.save_dir:
        cmd += ["--save", str(Path(a.save_dir) / f"test{i:02d}_{t['slug']}")]
    cmd += a.extra
    start, t0 = utc_now(), time.monotonic()
    header = f"{RULE}\nTEST {i}/{n}  {t['desc']}\nUTC start: {start}\nCommand: {' '.join(cmd)}\n{'-' * 100}\n"
    log.write(header)
    log.flush()
    print("\n" + header, end="", flush=True)
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"}, bufsize=0)
    buf, last = b"", None
    deadline = t0 + a.duration + a.timeout_margin
    try:
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not chunk:
                break
            sys.stdout.write(chunk.decode(errors="replace"))
            sys.stdout.flush()
            buf += chunk
            # status lines are redrawn with \r on the console; in the log each redraw is its own line
            *lines, buf = re.split(rb"\r\n|\r|\n", buf)
            for raw in lines:
                line = raw.decode(errors="replace").rstrip()
                if line and line != last:
                    log.write(line + "\n")
                    last = line
            log.flush()
            if time.monotonic() > deadline:
                log.write(f"[test_matrix] timeout after {a.duration + a.timeout_margin:g}s; interrupting the call\n")
                proc.send_signal(signal.SIGINT)
                deadline = float("inf")
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)  # let the client hang up the call
        proc.wait(timeout=30)
        raise
    finally:
        if buf.strip():
            log.write(buf.decode(errors="replace").rstrip() + "\n")
        code = proc.wait()
        footer = f"{'-' * 100}\nUTC end: {utc_now()}  (exit code {code}, {time.monotonic() - t0:.1f} s wall time)\n"
        log.write(footer)
        log.flush()
        print("\n" + footer, end="", flush=True)
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--to", help="detector phone number (required unless --fake)")
    p.add_argument("--payload", default="0x0123456789ABCDEF")
    p.add_argument("--delays", type=float, nargs="+", default=[2.0, 3.0], help="initial delays before frame 1 (s)")
    p.add_argument("--intervals", type=float, nargs="+", default=[1.0, 2.0], help="intervals between frames (s)")
    p.add_argument("--duration", type=float, default=30.0, help="length of each call (s)")
    p.add_argument("--pause", type=float, default=5.0, help="pause between calls (s)")
    p.add_argument("--timeout-margin", type=float, default=60.0, help="kill a call this long after --duration")
    p.add_argument("--log", default="test.log", help="log file (appended)")
    p.add_argument("--save-dir", help="save each test's audio + tx_frames.csv under this directory")
    p.add_argument("--fake", action="store_true", help="run against the fake Telnyx + fake detector (no real calls)")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra testbed_pstn.py arguments for every test")
    a = p.parse_args()
    a.extra = [x for x in a.extra if x != "--"]
    if not a.to:
        if not a.fake:
            p.error("--to is required (the detector's phone number), or use --fake")
        a.to = "+15550100002"
    a.to = e164(a.to)
    tests = build_tests(a)

    if a.dry_run:
        for i, t in enumerate(tests, 1):
            print(f"{i}. {t['desc']}\n   {' '.join(['python', 'testbed_pstn.py', *t['args'], *a.extra])}")
        return

    with open(a.log, "a") as log:
        log.write(f"\n{RULE}\nTEST RUN started {utc_now()}  ({len(tests)} tests, {'FAKE Telnyx' if a.fake else 'real calls'} "
                  f"to {a.to}, payload {a.payload}, code {git_rev()})\n")
        results = []
        try:
            for i, t in enumerate(tests, 1):
                results.append((i, t["desc"], run_test(i, len(tests), t, a, log)))
                if i < len(tests):
                    time.sleep(a.pause)
        except KeyboardInterrupt:
            log.write(f"[test_matrix] interrupted by user at {utc_now()}\n")
            print("\ninterrupted")
        summary = f"{RULE}\nTEST RUN finished {utc_now()}\n" + "".join(
            f"  {i}. exit {code}: {desc}\n" for i, desc, code in results)
        log.write(summary)
        print("\n" + summary + f"Log: {Path(a.log).resolve()}")


if __name__ == "__main__":
    main()
