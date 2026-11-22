"""Read only the original and budget-corrected guide-completion jobs and export their original artifacts."""
from pathlib import Path

if __package__:
    from .slurm_result_snapshot import collect_snapshot
else:
    from slurm_result_snapshot import collect_snapshot


if __name__ == "__main__":
    collect_snapshot(
        Path.home(),
        [
            ('native_completion_20261116', ('0', '1', '2')),
            ('aperture_distance_20261116', ()),
            ('aperture512_20261116', ('0', '1', '2')),
        ],
        'guide_completion_512_snapshot.zip',
        report_completion=True,
    )
