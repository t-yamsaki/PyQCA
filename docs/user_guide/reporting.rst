Reporting and reproducibility
=============================

Unified result objects can be inspected in notebooks and exported for research
records.

Markdown and LaTeX
------------------

.. code-block:: python

   from pathlib import Path

   from qca import generate_markdown_report, to_latex_table

   Path("reports").mkdir(exist_ok=True)
   generate_markdown_report(result, path="reports/analysis.md")
   to_latex_table(
       result,
       table="solutions",
       path="reports/solutions.tex",
   )

Reproducibility metadata
------------------------

.. code-block:: python

   from qca import (
       ExperimentLogger,
       collect_reproducibility_metadata,
   )

   metadata = collect_reproducibility_metadata(
       result,
       extra={"dataset": "study-1"},
   )
   ExperimentLogger("reports/experiments.jsonl").log(
       result,
       name="baseline",
   )

Jupyter summaries
-----------------

.. code-block:: python

   summary = result.to_jupyter_summary()
   display(summary)

The notebook representation intentionally provides a concise summary. Use the
DataFrame properties and export functions for complete analytical records.

Truth-table visualization
--------------------------

.. code-block:: python

   from qca.viz import plot_truth_table

   plot_truth_table(
       model,
       outcome_threshold=0.8,
       pri_cut=0.5,
       frequency_cutoff=2,
   )

The condition grid, Outcome Mean, and Row Consistency use the same row order.
``outcome_threshold`` is the row-consistency cutoff used by
``model.build_truth_table``, not an outcome-mean cutoff. Its dashed reference
line appears on Row Consistency. The in/out labels and outlines also apply
``pri_cut`` and ``frequency_cutoff``; excluded rows remain visible.

Supply the cutoffs used in analysis explicitly, including when using
``draw_truth_table`` with existing axes. A plot of a model does not automatically
inherit parameters from a previous ``fit()`` call. The plotting corrections
leave numerical truth-table and minimization results unchanged.
