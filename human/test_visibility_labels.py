"""Intermediate visibility levels must remain distinguishable in reports."""
from types import SimpleNamespace

from human.build_human_sm3_plots import group_style
from human.build_human_qc_report import COLORS


def test_half_step_visibility_levels_have_distinct_labels_and_colors():
    levels = [.8, .85, .9, .95, 1.]
    styles = [group_style(SimpleNamespace(background=1, visibility=v)) for v in levels]
    assert [row[2] for row in styles] == ['0.8', '0.85', '0.9', '0.95', '1']
    assert len({row[0] for row in styles}) == len(levels)
    assert len({COLORS[v] for v in levels}) == len(levels)


def test_no_background_remains_distinct_at_the_same_visibility():
    clear = group_style(SimpleNamespace(background=-1, visibility=1.))
    background = group_style(SimpleNamespace(background=1, visibility=1.))
    assert clear[0] != background[0]
    assert clear[1] == '--' and background[1] == '-'
    assert clear[2] == 'No background, 1'
