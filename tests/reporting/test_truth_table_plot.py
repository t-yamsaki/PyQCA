"""Regressions for truth-table row alignment and inclusion displays."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qca import CSQCA, FSQCA, MVQCA

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qca.viz import draw_truth_table, plot_truth_table  # noqa: E402


@pytest.fixture
def model():
    return CSQCA(
        pd.DataFrame(
            {
                "A": [0, 0, 0, 1, 1, 1, 1, 1],
                "B": [0, 0, 1, 0, 0, 1, 1, 1],
                "Y": [0, 0, 1, 0, 1, 1, 1, 0],
            }
        ),
        outcome="Y",
        conditions=["A", "B"],
    )


@pytest.mark.parametrize("origin", ["upper", "lower"])
@pytest.mark.parametrize(
    "engine,single_row",
    [(CSQCA, False), (FSQCA, False), (MVQCA, False), (CSQCA, True), (FSQCA, True)],
)
def test_bar_centers_align_with_condition_rows(origin, engine, single_row):
    data = pd.DataFrame(
        {"A": [0, 0, 1, 1], "B": [0, 1, 0, 1], "Y": [0.1, 0.8, 0.3, 0.6]}
    )
    if engine is CSQCA:
        data["Y"] = [0, 1, 0, 1]
    if engine is MVQCA:
        data["A"] = data["A"].map({0: "low", 1: "high"})
        data["B"] = data["B"].map({0: "north", 1: "south"})
    if single_row:
        data = data.iloc[:1]
    model = engine(data, outcome="Y", conditions=["A", "B"])
    rows = model.build_truth_table()
    with matplotlib.rc_context({"image.origin": origin}):
        fig = plot_truth_table(model)
    try:
        fig.canvas.draw()
        condition_ax, outcome_ax, consistency_ax = fig.axes
        assert condition_ax.yaxis_inverted()
        for ax, values in (
            (outcome_ax, [row.outcome_mean for row in rows]),
            (consistency_ax, [row.outcome_raw_consist for row in rows]),
        ):
            assert ax.get_ylim() == pytest.approx(condition_ax.get_ylim())
            for index, (bar, value) in enumerate(zip(ax.patches, values, strict=True)):
                center = bar.get_y() + bar.get_height() / 2
                assert bar.get_width() == pytest.approx(value)
                assert ax.transData.transform((0, center))[1] == pytest.approx(
                    condition_ax.transData.transform((0, index))[1]
                )
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "pri_cut,frequency_cutoff", [(0.0, 1), (0.8, 1), (0.0, 2), (0.6, 2)]
)
@pytest.mark.parametrize("entrypoint", ["plot", "draw"])
def test_inclusion_and_reference_line_use_requested_cutoffs(
    model, pri_cut, frequency_cutoff, entrypoint
):
    cutoff = 0.6
    rows = model.build_truth_table(
        cutoff, pri_cut=pri_cut, frequency_cutoff=frequency_cutoff
    )
    if entrypoint == "plot":
        fig = plot_truth_table(
            model,
            outcome_threshold=cutoff,
            pri_cut=pri_cut,
            frequency_cutoff=frequency_cutoff,
        )
    else:
        fig, axes = plt.subplots(1, 3)
        draw_truth_table(
            model,
            *axes,
            outcome_threshold=cutoff,
            pri_cut=pri_cut,
            frequency_cutoff=frequency_cutoff,
        )
    try:
        condition_ax, outcome_ax, consistency_ax = fig.axes
        assert [
            label.get_text().rsplit(" | ", 1)[1]
            for label in condition_ax.get_yticklabels()
        ] == ["in" if row.include else "out" for row in rows]
        assert [patch.get_y() + 0.5 for patch in condition_ax.patches] == [
            index for index, row in enumerate(rows) if row.include
        ]
        assert not outcome_ax.lines
        assert len(consistency_ax.lines) == 1
        np.testing.assert_allclose(consistency_ax.lines[0].get_xdata(), cutoff)
        assert outcome_ax.get_ylim() == pytest.approx(condition_ax.get_ylim())
        assert consistency_ax.get_ylim() == pytest.approx(condition_ax.get_ylim())
    finally:
        plt.close(fig)


def test_empty_truth_table_keeps_empty_message():
    model = FSQCA(pd.DataFrame({"A": [0.5], "Y": [0.8]}), outcome="Y", conditions=["A"])
    with pytest.warns(UserWarning, match="excluded from truth-table row assignment"):
        fig = plot_truth_table(model)
    try:
        assert any(
            text.get_text() == "Truth table is empty" for text in fig.axes[0].texts
        )
        assert not fig.axes[1].patches
        assert not fig.axes[2].patches
    finally:
        plt.close(fig)
