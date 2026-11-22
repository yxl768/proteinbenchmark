"""Read task-scoped Slurm receipts and export original result files (Python3.6)."""
from pathlib import Path

if __package__:
    from .slurm_result_snapshot import collect_snapshot
else:
    from slurm_result_snapshot import collect_snapshot


if __name__ == "__main__":
    collect_snapshot(
        Path.home(),
        [
            ('native_controls_20261115', None),
            ('native_family_qa_20261115', None),
        ],
        'native_supplement_snapshot.zip',
    )
