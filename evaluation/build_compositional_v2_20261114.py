"""Version a pre-inference correction; preserve the untouched v1 preflight."""
from conformation_grounding.io import ROOT, sha256, dump


def render_source(text):
    changes = {
        "'experiments/md_reaudit_20261114/compositional_qa'": "'experiments/md_reaudit_20261114/compositional_qa_v2'",
        "'review/md_reaudit_20261114/compositional_qa'": "'review/md_reaudit_20261114/compositional_qa_v2'",
        "('interface_count', 2, 8)": "('interface_count', 2, 1)",
        'stride8 (two-residue contact regions)': 'stride1 (two-residue contact regions)',
        "change=('increased' if delta > 0 else 'decreased' if delta < 0 else 'stable') if available else None":
        "change=('stable' if q['task'] == 'interface_angle' and abs(delta) <= 1 else 'increased' if delta > 0 else 'decreased' if delta < 0 else 'stable') if available else None",
        'Exact unchanged value means stable; the selection band does not redefine the numerical sign.':
        'For this angular task, change=stable when abs(delta)<=1degree; otherwise increased or decreased.',
        'angle1deg, with0.5/2deg sensitivity; counts exact integers;':
        'angle1deg, with0.5/2deg evidence sensitivity, stable direction band abs(delta)<=1deg; counts exact integers;',
    }
    for old, new in changes.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def main():
    source = ROOT / "evaluation/compositional_qa_20261114.py"
    destination = ROOT / "evaluation/compositional_qa_v2_20261114.py"
    text = render_source(source.read_text(encoding="utf-8"))
    body = text.replace("\n", "\r\n").encode("utf-8")
    if destination.exists():
        assert destination.read_bytes() == body
    else:
        destination.write_bytes(body)
    dump(ROOT / 'review/md_reaudit_20261114/compositional_v2_preflight_change.json', dict(
        parent_code_sha256=sha256(source), parent_protocol_sha256=sha256(ROOT / 'experiments/md_reaudit_20261114/compositional_qa/protocol.json'),
        new_code_sha256=sha256(destination), new_model_generations_before_change=0,
        changes=['Correct angular direction label to the predeclared 1degree stable band.',
                 'Densify candidate contact-region starts from stride8 to stride1 before inference; retain the same geometric margin, quotas and hash selection.'],
        old_protocol_and_questions_preserved=True))
    print('VERSIONED_PREFLIGHT', destination.name, sha256(destination))


if __name__ == "__main__":
    main()
