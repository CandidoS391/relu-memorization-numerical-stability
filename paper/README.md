# Numerical Stability and Memorization in Two-Layer ReLU Networks

*Candido Seneriches IV*

A two-layer ReLU network can fit arbitrary labels on a finite set of distinct inputs. How accurately can a computer calculate its weights and evaluate its predictions? And how well does it predict labels for new inputs? This paper studies those questions through a triangular interpolation matrix, a recurrence for the output weights, and five numerical experiments.

**Draft status.** The current manuscript contains the abstract, an outline of the seven main sections, and a worked example in Appendix A. The [project overview](../README.md#experiments) summarizes the experimental findings. The figures and measurements are available separately below.

## Compile and view the paper

The repository includes the LaTeX source. To generate the PDF, install a TeX distribution that includes pdfLaTeX and `latexmk` (such as TeX Live or MacTeX). From the repository root, run

```sh
cd paper
latexmk -pdf main.tex
```

Open `paper/main.pdf` in a PDF viewer. On macOS, run `open main.pdf` from the same `paper/` directory. After editing a section, rerun `latexmk -pdf main.tex` to refresh the PDF.

For an online build, upload the contents of `paper/` to an Overleaf project, keeping the `sections/` directory intact. Select [main.tex](main.tex) as the main document, choose pdfLaTeX, and click **Recompile** to view the preview.

## Manuscript outline

[main.tex](main.tex) contains the abstract and loads the following files in reading order.

| Section | Purpose |
| --- | --- |
| [Introduction](sections/introduction.tex) | Introduce the distinction between memorization, numerical accuracy, and generalization. |
| [Mathematical Framework](sections/mathematical_framework.tex) | Construct the triangular interpolation matrix and derive the weight recurrence from divided differences. |
| [Conditioning and Stability Analysis](sections/conditioning_stability.tex) | Relate sample spacing and bias placement to inverse-norm bounds and sensitivity to errors. |
| [Experimental Methodology](sections/experimental_methodology.tex) | Describe the synthetic data, projection strategies, precision settings, MNIST label shuffling, and evaluation metrics. |
| [Numerical Results](sections/numerical_results.tex) | Present the five experiments in the order shown below. |
| [Discussion](sections/discussion.tex) | Interpret the measurements in light of the theoretical bounds and identify limitations and open questions. |
| [Conclusion](sections/conclusion.tex) | Summarize when exact interpolation is numerically reliable and what it implies for prediction. |
| [Appendix A](sections/appendix_derivations.tex) | Work through a three-by-three matrix factorization and derive the upper bound on the inverse infinity norm for $1/2 < t \leq 1$. |

## Figures and numerical data

Each experiment links to its notebook, saved PNG figures, and CSV measurements. Open a figure on GitHub to inspect the plot, or open the corresponding CSV and select **Download raw file** to explore individual values locally.

| Experiment and notebook | Figures | Measurements |
| --- | --- | --- |
| [E1 · Conditioning and scaling](../E1_conditioning_scaling.ipynb) | [Uniform spacing](../data/E1/conditioning_uniform.png) · [Nonuniform spacing](../data/E1/conditioning_nonuniform.png) | [Condition numbers](../data/E1/conditioning.csv) · [Scaling fits](../data/E1/descriptive_fits.csv) |
| [E2 · Recurrence stability](../E2_stability_bounds.ipynb) | [Inverse-norm bounds](../data/E2/bounds.png) · [Recurrence states](../data/E2/recurrence_states.png) | [Bounds and perturbations](../data/E2/stability.csv) · [State magnitudes](../data/E2/recurrence_states.csv) |
| [E3 · Projection geometry](../E3_projection_geometry.ipynb) | [Spacing and conditioning](../data/E3/spacing_vs_conditioning.png) · [Gap distributions](../data/E3/gap_distributions.png) | [Projection trials](../data/E3/projections.csv) · [Individual gaps](../data/E3/projected_gaps.csv) · [Strategy summary](../data/E3/strategy_summary.csv) |
| [E4 · Floating-point accuracy](../E4_floating_point_accuracy.ipynb) | [Forward error](../data/E4/forward_error_inf.png) · [Residuals](../data/E4/precision_residuals.png) · Weight error for the [ideal](../data/E4/relative_weight_error_ideal.png) and [represented](../data/E4/relative_weight_error_represented.png) matrices | [All attempts](../data/E4/accuracy_all_attempts.csv) · [Failures and warnings](../data/E4/failures_and_warnings.csv) |
| [E5 · Label structure and generalization](../E5_label_structure.ipynb) | [Label structure and weights](../data/E5/label_structure_weights.png) · [Weights and test accuracy](../data/E5/weights_test_accuracy.png) | [Individual trials](../data/E5/label_comparisons_all_attempts.csv) · [Condition summary](../data/E5/condition_summary.csv) |

For example, the E5 summary reports mean MNIST test accuracy of **83.20%** with original labels and **49.66%** with shuffled labels. To trace those averages to individual runs, group the trial rows by `condition` and compare `test_accuracy` across `projection_seed` and `shuffle`.

Each experiment directory also includes `configuration.json` for the run settings and `correctness_checks.csv` for numerical checks. Consult the reliability and status columns where available before interpreting extreme values. The [data README](../data/README.md) describes the datasets and reproducibility details.
