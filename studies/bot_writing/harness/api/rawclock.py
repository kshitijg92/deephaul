"""The clock every time limit of the harness is measured on: CLOCK_MONOTONIC_RAW.

Why not time.monotonic() (CLOCK_MONOTONIC): the kernel slews that clock to follow its time source, and on this
machine (WSL2 under Hyper-V) it was found running about 4% fast (30.01 s on
CLOCK_MONOTONIC against 28.93 s on the raw clock and 28.85 s on the wall clock; measured again the same day over 60 s:
60.00 / 57.65 / 57.50). A 60-minute budget on it lasted about 57.7 real minutes.
Why not the wall clock: Hyper-V's time sync steps it (here about one second back every 30 s), and a step must not
lengthen or shorten a session.
The raw clock is the hardware counter without slewing and without steps; it agreed with the wall clock to 0.3%.

Kernel timers (sleep, select and wait timeouts) still run on CLOCK_MONOTONIC. The harness therefore never trusts a
timeout to have lasted its nominal length: every limit is a deadline on this clock that is checked again after each
wait (a wait that returns early is simply repeated for the rest).
"""
import time


def now():
    """Seconds on the raw monotonic clock (only differences mean anything)."""
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def snapshot():
    """The clocks side by side, for the record in status.json: raw, slewed monotonic and wall."""
    return dict(raw=now(), monotonic=time.monotonic(), wall=time.time())
