"""The code-map diagrams point at code by anchor (file::name), and the viewer in docs/diagrams/index.html is built from them.

These fail when an anchor no longer resolves, when a split figure loses a box or an arrow, or when the viewer loses a control it promises."""

from pathlib import Path

import pytest

from scripts import gen_code_map as gen

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def built():
    cm = gen.CodeMap()
    renderer = gen.Renderer(cm)
    return cm, renderer, gen.build_diagrams(cm)


def test_every_diagram_anchor_resolves_to_a_file_and_a_line(built):
    cm, _, diagrams = built
    assert len(diagrams) >= 12
    missing = gen.resolve_all()
    assert not missing, 'anchors that no longer resolve (rename the anchor in scripts/gen_code_map.py or regenerate):\n' + '\n'.join(f'  {slug}: {anchor}' for slug, anchor in missing)
    for diagram in diagrams:
        for anchor in diagram.anchors():
            found = cm.resolve(anchor)
            assert found['file'] and found['line'] >= 1, f'{diagram.slug}: {anchor} has no line'


def test_split_figures_keep_every_box_and_arrow_and_stay_small_enough_to_read(built):
    _, _, diagrams = built
    slugs = {d.slug for d in diagrams}
    for d in diagrams:
        limit = 6 if d.kind == 'sequence' else 18
        assert len(d.nodes) <= limit, f'{d.slug} has {len(d.nodes)} boxes; split it so that fit-to-screen stays readable (limit {limit})'
        for node in d.nodes.values():
            if node['kind'] == 'stub':
                assert node['goto'] in slugs, f'{d.slug}: {node["id"]} points to a part that does not exist'
        for item in d.items:
            if item[0] == 'edge':
                assert item[1] in d.nodes and item[2] in d.nodes, f'{d.slug}: arrow {item[1]} -> {item[2]} has a missing end'
    families: dict[str, list] = {}
    for d in diagrams:
        families.setdefault(d.family, []).append(d)
    for family, parts in families.items():
        if parts[0].part:
            assert [p.part['i'] for p in parts] == list(range(1, len(parts) + 1)) and all(p.part['n'] == len(parts) for p in parts), f'{family}: part numbers are not 1..n'


def test_generic_split_loses_nothing_and_names_the_arrows_between_parts():
    d = gen.Diagram('99-test', 'Test figure', 'flowchart', 'intro', 'LR')
    ids = []
    for group in ('first', 'second', 'third'):
        d.group(group)
        for number in range(4):
            ids.append(d.n(f'{group[0]}{number}', 'app/chat.py::Chat._turn', 'code'))
    d.e('f0', 'f1', 'inside')
    d.e('f3', 's0', 'first to second')
    d.e('s3', 't0', 'second to third')
    parts = gen.split_flowchart(d, 5)
    assert len(parts) == 3
    kept = [nid for p in parts for nid, n in p.nodes.items() if n['kind'] != 'stub']
    assert sorted(kept) == sorted(ids), 'every box of the original appears in exactly one part'
    assert any(item[3] == 'inside' for p in parts for item in p.items if item[0] == 'edge')
    leaving = [(p.slug, item) for p in parts for item in p.items if item[0] == 'edge' and p.nodes[item[2]]['kind'] == 'stub']
    assert {item[3] for _, item in leaving} == {'first to second', 'second to third'}, 'a hand-off keeps the name of its arrow'
    assert all('Hand-offs' in p.extra for p in parts[:2])


def test_viewer_has_every_control_and_a_detail_record_for_every_box(built):
    cm, renderer, diagrams = built
    html = gen.render_html(cm, diagrams, renderer)
    for control in ('id="btn-fit"', 'id="btn-width"', 'id="btn-100"', 'id="btn-in"', 'id="btn-out"', 'id="btn-full"', 'id="btn-tab"', 'id="btn-svg"', 'id="tab-diagram"', 'id="tab-table"',
                    'id="q"', 'id="panel"', 'id="stage"', 'id="btn-menu"'):
        assert control in html, f'the viewer lost {control}'
    for promise in ('requestFullscreen', "addEventListener('wheel'", "addEventListener('dblclick'", 'replaceState', 'XMLSerializer', 'useMaxWidth: false', "theme: 'neutral'", "fontSize: '16px'"):
        assert promise in html, f'the viewer lost {promise}'
    data = gen.viewer_data(cm, diagrams, renderer)
    assert len(data['diagrams']) == len(diagrams)
    for diagram in data['diagrams']:
        assert diagram['nodes'], diagram['id']
        for node_id, info in diagram['nodes'].items():
            assert info['name'] and info['file'] and info['line'] >= 1, f'{diagram["id"]}: box {node_id} has no name, file or line'
        for a, b, _, _ in diagram['edges']:
            assert a in diagram['nodes'] and b in diagram['nodes']
    assert (ROOT / 'docs/diagrams/vendor/mermaid.min.js').is_file(), 'the viewer loads Mermaid from docs/diagrams/vendor (see the message in index.html)'
    # The detail panel gets its "Called by" and "Calls" from the index.
    chat_turn = next(info for diagram in data['diagrams'] for info in diagram['nodes'].values() if info['file'] == 'app/chat.py' and info['name'] == 'Chat._turn')
    assert chat_turn['callers'] and chat_turn['calls']


def test_editor_link_template_is_off_by_default_and_reaches_the_viewer(built, monkeypatch):
    cm, renderer, diagrams = built
    assert gen.EDITOR_URL_TEMPLATE == ''
    assert gen.viewer_data(cm, diagrams, renderer)['editor'] == ''
    monkeypatch.setattr(gen, 'EDITOR_URL_TEMPLATE', 'vscode://file/{abs_path}:{line}')
    data = gen.viewer_data(cm, diagrams, renderer)
    assert data['editor'] == 'vscode://file/{abs_path}:{line}' and data['root'] == gen.ROOT.as_posix()
    assert "DATA.editor.replace('{abs_path}'" in gen.HTML
