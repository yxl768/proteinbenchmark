"""Restore byte-exact evaluation scripts from their frozen bases and version rules."""
import argparse
import hashlib
from pathlib import Path

from cluster.frozen_cpu_runners import write_frozen_sources
from evaluation import (
    build_compositional_v2_20261114,
    build_native_extension_scripts_20261117,
    build_remaining_pair_sweep_20261114,
)


SOURCE_DIR = Path(__file__).resolve().parent
SOURCE_SPECS = {
    "compositional_qa_v2_20261114.py": ("\r\n", "24c85af346ffce8f867cdcf4a33165682bc711bca877c20781c794e0df5d9f49"),
    "native_extension_packet_20261117.py": ("\n", "65174b8e1f6b962ed255f1b2939673a9a67d05ef6b1acbfbca2b412b979d368b"),
    "native_extension_base_packet_20261117.py": ("\n", "fb1da0d45b3a3d189496eb97504e6e5f51d5ee8b15cd814fcf6adfed4be7f66e"),
    "pocket_sequence_remainder_20261114.py": ("\n", "273fba1398284ed0a7e5daca1c987ba5e612430cdce44d42747f94887e010c22"),
    "strict_unselected_states_20261119.py": ("\n", "2145e478ad45abe37a9f35c0397e5a628263ed0e5202e2bb6ef6824e061c9e12"),
    "strict_unselected_remaining_20261119.py": ("\r\n", "3c53bed704a95b9b384d5ea7722025e0a845280d703b366ed48cb3b90f81f180"),
}


def render_strict_cohort(text, cohort, max_accessions):
    """Build an earlier screen with its original accession cap and prior cohorts."""
    max_specs = max_accessions * 3
    changes = {
        "NAME='strict_unselected_final_20261119'": f"NAME='strict_unselected_{cohort}_20261119'",
        "MAX_ACCESSIONS=2048": f"MAX_ACCESSIONS={max_accessions}",
        ",('strict_unselected_remaining_20261119','source_sample.json')": "",
        "first2048accessions": f"first{max_accessions}accessions",
        "at most6144specs": f"at most{max_specs}specs",
        "max_accessions=2048,max_specs=6144": f"max_accessions={max_accessions},max_specs={max_specs}",
    }
    if cohort == "states":
        changes[",('strict_unselected_states_20261119','source_sample.json')"] = ""
    for old, new in changes.items():
        if text.count(old) != 1:
            raise ValueError(f"Expected one {old!r} in the strict cohort base")
        text = text.replace(old, new)
    return text


def frozen_sources():
    def read(name):
        return (SOURCE_DIR / name).read_text(encoding="utf-8")

    strict = read("strict_unselected_final_20261119.py")
    rendered = {
        "compositional_qa_v2_20261114.py": build_compositional_v2_20261114.render_source(
            read("compositional_qa_20261114.py")
        ),
        "native_extension_packet_20261117.py": build_native_extension_scripts_20261117.render_extension_packet(
            read("native_completion_packet_20261116.py")
        ),
        "native_extension_base_packet_20261117.py": build_native_extension_scripts_20261117.render_base_packet(
            read("native_family_packet_20261115.py")
        ),
        "pocket_sequence_remainder_20261114.py": build_remaining_pair_sweep_20261114.render_source(
            read("pocket_sequence_next48_20261114.py")
        ),
        "strict_unselected_states_20261119.py": render_strict_cohort(strict, "states", 128),
        "strict_unselected_remaining_20261119.py": render_strict_cohort(strict, "remaining", 384),
    }

    sources = {}
    for name, text in rendered.items():
        eol, expected = SOURCE_SPECS[name]
        body = text.replace("\n", eol).encode("utf-8")
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError(f"Generated evaluation source has a different frozen SHA-256: {name}")
        sources[name] = body
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the scripts to this directory.")
    args = parser.parse_args()
    sources = frozen_sources()
    if args.output:
        write_frozen_sources(args.output, sources)
    print(f"Verified {len(sources)} frozen evaluation scripts.")


if __name__ == "__main__":
    main()
