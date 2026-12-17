"""Smoke evaluation for the validation gate.

Runs the evaluation suite on a tiny fixture checkpoint. Must finish in under two
minutes on CPU, with no GPU, no MIDI hardware and no network.

Placeholder: the evaluation suite (DEL6) does not exist yet, so this exits 0 as a
no-op, letting the validation gate pass on foundational work. Replace it with the
real smoke evaluation when DEL6 lands.
"""

import sys


def main() -> int:
    print("eval-smoke: placeholder, no evaluation suite yet (DEL6); passing as no-op")
    return 0


if __name__ == "__main__":
    sys.exit(main())
