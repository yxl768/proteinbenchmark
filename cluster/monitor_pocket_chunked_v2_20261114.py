"""Read-only monitor and evidence archive for the CPU prefill retry."""
import sys
from pathlib import Path

if __package__:
    from .pocket_retry_snapshot import collect_snapshot
else:
    from pocket_retry_snapshot import collect_snapshot


def main():
    collect_snapshot(
        Path.home(), 'pocket_qa_chunked_v2_20261114', 'pocket_chunked_v2', bundle="--bundle" in sys.argv
    )


if __name__ == "__main__":
    main()
