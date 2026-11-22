"""Build the byte-exact standalone runners for the original supplementary CPU packets."""
import argparse
from pathlib import Path


BASE_RUNNER = "remaining_qa_cpu_20261111.py"
# The common runner is also the frozen November 11 entry point. Job names, export
# paths, line endings and the week-eight scheduling choices are part of the packets.
VARIANTS = {
    "atcase_qa_cpu_20261113.py": ("pb_atcase_qa_20261113", "remaining_qa_results.zip"),
    "aperture_distance_cpu_20261116.py": ("pb_aperture_distance_20261116", "aperture_distance_results.zip"),
    "week8_cpu_20261110.py": ("pb_week8_cpu_20261110", "week8_results.zip"),
}
WEEK8_OVERRIDES = (
    ("--time=06:00:00", "--time=02:00:00"),
    (
        "# Fixed task/length order; no response-dependent selection.",
        "# Complete pocket QA first, then all matched gate/interface batches.",
    ),
    ('lambda x:(x[0]["task"],', 'lambda x:(x[0]["task"]!="pocket",'),
)


def frozen_sources():
    """Render each standalone source from the November 11 implementation."""
    base_path = Path(__file__).with_name(BASE_RUNNER)
    base = base_path.read_text(encoding="utf-8")
    sources = {BASE_RUNNER: base.replace("\n", "\r\n").encode("utf-8")}
    for name, (job, archive) in VARIANTS.items():
        replacements = (
            ("pb_remaining_qa_20261111", job),
            ("remaining_qa_results.zip", archive),
        )
        if name == "week8_cpu_20261110.py":
            replacements += WEEK8_OVERRIDES
        source = base
        for original, replacement in replacements:
            if source.count(original) != 1:
                raise ValueError(f"Expected one {original!r} in {BASE_RUNNER}")
            source = source.replace(original, replacement)
        sources[name] = source.encode("utf-8")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the runners to a separate directory.")
    args = parser.parse_args()
    source_dir = Path(__file__).resolve().parent
    output = args.output.resolve() if args.output else None
    if output == source_dir:
        parser.error("--output must be separate from the source directory")

    sources = frozen_sources()
    for name, source in sources.items():
        if (source_dir / name).read_bytes() != source:
            raise ValueError(f"Frozen source differs from its generated version: {name}")

    if output:
        output.mkdir(parents=True, exist_ok=True)
        for name, source in sources.items():
            path = output / name
            try:
                with path.open("xb") as stream:
                    stream.write(source)
            except FileExistsError:
                if path.read_bytes() != source:
                    raise ValueError(f"Existing runner differs: {path}") from None
    print(f"Verified {len(sources)} frozen standalone CPU runners.")


if __name__ == "__main__":
    main()
