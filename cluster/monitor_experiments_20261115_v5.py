"""Read-only combined experiment monitoring and JSON/log evidence export."""
from pathlib import Path

if __package__:
    from .experiment_snapshot import collect_snapshot
else:
    from experiment_snapshot import collect_snapshot


if __name__ == "__main__":
    collect_snapshot(Path.home(), "experiments_snapshot_v5.zip", include_stage5=True)
