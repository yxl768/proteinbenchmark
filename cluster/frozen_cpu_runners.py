"""Build the byte-exact cluster scripts for historical experiment packets."""
import argparse
import hashlib
import json
from pathlib import Path


BASE_RUNNER = "remaining_qa_cpu_20261111.py"
SOURCE_DIR = Path(__file__).resolve().parent
ARCHIVED_VARIANTS = json.loads((SOURCE_DIR / "frozen_runner_variants.json").read_text(encoding="utf-8"))
FROZEN_SHA256 = {
    BASE_RUNNER: "2ad84d878d06ce58c2a788cb301830da45a9f3080b798ccd9c578e4046f980bb",
    "atcase_qa_cpu_20261113.py": "36ec25118ef16f39d22462a9176b6e6d3f4e76778b0ac616ccd21aad6462c321",
    "aperture_distance_cpu_20261116.py": "269ce91d76d5d2849e5f2d244cca7791f5fb4feb12e58fc8a2c31649a0bee7f7",
    "week8_cpu_20261110.py": "532cb42797f27696ba4f3e7e9648b785f82473930debc34d172283b118ce55d6",
    **{name: rule["sha256"] for name, rule in ARCHIVED_VARIANTS.items()},
}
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
    """Reconstruct the original standalone sources without modifying their base files."""
    base_path = SOURCE_DIR / BASE_RUNNER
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
    for name, rule in ARCHIVED_VARIANTS.items():
        parent = rule["base"]
        base_bytes = sources[parent] if parent in sources else (SOURCE_DIR / parent).read_bytes()
        base_lf = base_bytes.replace(b"\r\n", b"\n")
        if hashlib.sha256(base_lf).hexdigest() != rule["base_lf_sha256"]:
            raise ValueError(f"Base source for {name} has changed: {parent}")

        # Work from the bottom so edits keep their original one-based line numbers.
        lines = base_lf.decode("utf-8").split("\n")
        for edit in reversed(rule["edits"]):
            start = edit["start_line"] - 1
            lines[start:start + edit["remove"]] = edit["lines"]
        eol = {"lf": "\n", "crlf": "\r\n"}[rule["eol"]]
        sources[name] = eol.join(lines).encode("utf-8")

    for name, body in sources.items():
        if hashlib.sha256(body).hexdigest() != FROZEN_SHA256[name]:
            raise ValueError(f"Generated runner has a different frozen SHA-256: {name}")
    return sources


def write_frozen_sources(output, sources):
    output.mkdir(parents=True, exist_ok=True)
    targets = {output / name: source for name, source in sources.items()}
    for path, source in targets.items():
        if path.exists() and path.read_bytes() != source:
            raise ValueError(f"Existing source differs: {path}")
    for path, source in targets.items():
        try:
            with path.open("xb") as stream:
                stream.write(source)
        except FileExistsError:
            if path.read_bytes() != source:
                raise ValueError(f"Existing source differs: {path}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the runners to this directory.")
    args = parser.parse_args()
    sources = frozen_sources()
    if args.output:
        write_frozen_sources(args.output, sources)
    print(f"Verified {len(sources)} frozen cluster scripts.")


if __name__ == "__main__":
    main()
