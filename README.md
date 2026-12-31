# Numerical Stability and Memorization in Two-Layer ReLU Networks: Revisiting a Finite-Sample Expressivity Construction

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Materials-CC%20BY%204.0-green.svg)](LICENSE-CC-BY-4.0)
[![Citation: CFF](https://img.shields.io/badge/Citation-CFF-orange.svg)](CITATION.cff)

Two-layer rectified linear (ReLU) networks can interpolate arbitrary labels on finite collections of distinct inputs. However, the mathematical existence of an interpolating network doesn't necessarily guarantee that its parameters can be computed and evaluated accurately using finite-precision arithmetic, nor that successful memorization will translate into generalization.

Thus, this project investigates the numerical properties of a constructive ReLU interpolation framework associated with Zhang et al. (2017), focusing on the relationship between finite-sample memorization, matrix conditioning, sample geometry, parameter sensitivity, and floating-point computation. Five computational experiments examine different aspects of this construction, connecting neural-network expressivity with numerical linear algebra, approximation theory, and statistical generalization.

A central result is the inverse interpolation matrix bound, valid for the bias parameter $t > \frac{1}{2}$:

```math
\left\lVert A^{-1} \right\rVert_{\infty}
\leq \frac{4}{(2t-1)g_{\min}}
```

Here, $g_{\min}$ denotes the minimum gap between consecutive interpolation points, including the auxiliary point. The bound is established in Experiment E2 as Proposition 1 and motivates the subsequent investigations of conditioning, projection geometry, and output-weight sensitivity.

The project distinguishes three related but separate questions:
- **Expressivity:** Does an exact interpolating network exist?
- **Numerical reliability**: Can its weights and outputs be computed accurately?
- **Generalization**: Does interpolation of the training data imply useful predictions on unseen observations?

## Repository

The five Jupyter notebooks at the repository root run experiments E1–E5.

```text
.
├── .gitignore
├── E1_conditioning_scaling.ipynb
├── E2_stability_bounds.ipynb
├── E3_projection_geometry.ipynb
├── E4_floating_point_accuracy.ipynb
├── E5_label_structure.ipynb
├── README.md
├── data/
│   ├── E1/
│   │   ├── conditioning.csv
│   │   ├── conditioning_nonuniform.png
│   │   ├── conditioning_uniform.png
│   │   ├── configuration.json
│   │   ├── correctness_checks.csv
│   │   ├── descriptive_fits.csv
│   │   └── svd_benchmark.csv
│   ├── E2/
│   │   ├── bound_violations_for_review.csv
│   │   ├── bounds.png
│   │   ├── configuration.json
│   │   ├── correctness_checks.csv
│   │   ├── recurrence_states.csv
│   │   ├── recurrence_states.png
│   │   └── stability.csv
│   ├── E3/
│   │   ├── configuration.json
│   │   ├── correctness_checks.csv
│   │   ├── gap_distributions.png
│   │   ├── projected_gaps.csv
│   │   ├── projections.csv
│   │   ├── spacing_vs_conditioning.png
│   │   └── strategy_summary.csv
│   ├── E4/
│   │   ├── accuracy_all_attempts.csv
│   │   ├── configuration.json
│   │   ├── correctness_checks.csv
│   │   ├── failures_and_warnings.csv
│   │   ├── forward_error_inf.png
│   │   ├── precision_residuals.png
│   │   ├── relative_weight_error_ideal.png
│   │   └── relative_weight_error_represented.png
│   ├── E5/
│   │   ├── condition_summary.csv
│   │   ├── configuration.json
│   │   ├── correctness_checks.csv
│   │   ├── label_comparisons_all_attempts.csv
│   │   ├── label_structure_weights.png
│   │   ├── training_subset.csv
│   │   └── weights_test_accuracy.png
│   └── README.md
└── paper/
    ├── README.md
    ├── main.tex
    ├── references.bib
    └── sections/
        ├── appendix_derivations.tex
        ├── conclusion.tex
        ├── conditioning_stability.tex
        ├── discussion.tex
        ├── experimental_methodology.tex
        ├── introduction.tex
        ├── mathematical_framework.tex
        └── numerical_results.tex
```

- `data/` stores saved experiment results, configurations, correctness checks, and figures. Its subdirectories cover conditioning and scaling (`E1/`), recurrence stability and perturbation bounds (`E2/`), projection geometry (`E3/`), floating-point accuracy (`E4/`), and label structure and generalization (`E5/`). [Data README](data/README.md)
- `paper/` contains the research paper's LaTeX entry point and bibliography. Its `sections/` subdirectory holds the individual manuscript sections and appendix derivations. [Paper README](paper/README.md)

## Experiments

This project consists of five Jupyter notebooks, each addressing a different aspect of numerical stability and finite-sample memorization. 

### E1 - Conditioning and Scaling

**Notebook:** `E1_conditioning_scaling.ipynb`

This experiment investigates how the spectral condition number of a two-layer ReLU interpolation matrix depends on sample count, projected input spacing, and hidden-neuron bias placement. Using uniform and nonuniform synthetic datasets, the experiment varies the bias parameter $t$ and estimates condition-number growth through singular-value decomposition.

The results reveal distinct scaling behaviors. For $t=0.5$, fitted condition numbers exhibit approximately cubic growth over the tested range, whereas $t=0.7$ and $t=1.0$ exhibit approximately quadratic growth. The fitted exponents lie within 0.025 of the predicted values 3, 2, and 2. The $t=0.3$ configuration grows super-polynomially over the four estimates that remain reliable, consistent with geometric growth, before exceeding the numerical resolution of floating-point estimates; the growth rate itself is not measured. These findings illustrate how different parameterizations of the same theoretically invertible construction can exhibit markedly different numerical sensitivity.

### E2: Recurrence Stability and Perturbation Bounds

**Notebook**: `E2_stability_bounds.ipynb`

This experiment investigates the recurrence governing the output weights of the ReLU interpolation network and its relationship to numerical sensitivity. The recurrence identifies three regimes determined by the bias parameter: amplification for $t < 1/2$, marginal propagation for $t = \frac{1}{2}$, and damping for $t > \frac{1}{2}$.

The analysis proves two-sided bounds on the infinity norm of the inverse interpolation matrix, $`\frac{1}{tg_{\min}} \le \|A^{-1}\|_\infty \le \frac{4}{(2t-1)g_{\min}}`$ (the upper bound is sharp for uniform spacing), and checks them numerically using controlled sample spacing and alternating labels, which are the worst case for this construction. Perturbation experiments demonstrate how small changes in prescribed labels can produce substantially different changes in output weights. The results motivate the conditioning behavior observed in E1 through the recurrence structure (the bound concerns $\|A^{-1}\|_\infty$ rather than $\kappa_2$ directly) while distinguishing mathematical sensitivity from floating-point solution accuracy.


### E3: Projection Geometry and Conditioning

**Notebook**: `E3_projection_geometry.ipynb`

This experiment investigates how projecting multidimensional observations onto a single axis influences the numerical conditioning of the resulting ReLU interpolation matrix. Using a fixed synthetic dataset in six dimensions, it compares random projections, principal component analysis (PCA), class-mean directions, and a best-of-K random-search strategy that favors larger normalized minimum projected gaps.

The results show that the condition number is roughly inversely proportional to the normalized minimum projected gap $G(a)$ over the tested directions. A scale-invariant inequality derived from the E2 bound shows that a small $G(a)$ forces ill-conditioning; the interval it gives is wide, so the tightness of the observed relationship is an empirical finding for this dataset. The spacing-based random-search strategy is never worse than the random baseline and is strictly better in most repetitions. PCA yields a larger condition number than every random direction on this dataset, illustrating that maximizing projected variance does not prevent closely spaced observations (a single deterministic observation, not a general claim). For the smooth targets used, the output weights are controlled by a boundary divided difference tied to the projected range rather than by the condition number. The experiment highlights the importance of data representation and shows that projection objectives need not coincide with numerical stability objectives.

### E4: Floating-Point Accuracy

**Notebook:** `E4_floating_point_accuracy.ipynb`

This experiment investigates how finite-precision arithmetic affects the computation and evaluation of theoretically exact ReLU interpolation networks. It compares Float32 and Float64 implementations using direct triangular substitution and recurrence-based weight calculations, alongside high-precision reference solutions.

The analysis distinguishes the ideal mathematical interpolation problem from the matrix actually represented in floating-point arithmetic. In the strongly amplifying regime ($t=0.3$), the exact weights grow geometrically (about $10^{49}$ at $n=128$) and the interpolation residual and network-evaluation error grow without bound, even though a unique exact solution continues to exist; Float32 overflows at $n=128$. The computed weights themselves, however, remain accurate relative to the stored matrix, so the failure lies in evaluating sums of very large cancelling terms, with error of order $u\,\||A||w|\|$, not in the relative accuracy of the weights. For $t=0.5$ and $t=1.0$, the construction is exactly representable, with zero error, at power-of-two sample counts, and errors appear only at $n=96$. These findings demonstrate that mathematical interpolability does not guarantee accurate finite-precision evaluation of the interpolating network, and that a residual screen relative to the labels alone can misattribute large-weight effects to solver instability.

### E5: Label Structure, Memorization, and Generalization

**Notebook:** `E5_label_structure.ipynb`

This experiment investigates how the arrangement of training labels influences the output weights and predictive behavior of a two-layer ReLU interpolation network. Using binary MNIST classification of handwritten digits 3 and 8, it compares original labels against randomly shuffled alternatives while holding the interpolation matrix fixed within each projection seed.

Both original and shuffled label configurations achieve accurate training interpolation. Shuffled labels produce more adjacent label transitions (roughly 78–107, against 33–37 for the original labels), but the output-weight magnitude is governed by whether a transition falls on a narrow projected gap, not by the transition count: for binary labels, $`\|w\|_\infty \le \frac{4}{(2t-1)g_{\min}}`$, and the weights vary widely across shuffles. Despite comparable memorization success, the original-label configurations achieve approximately 82–84% test accuracy, while shuffled-label configurations perform near chance level (a constant prediction scores 50.9% on the test split). No baseline classifier on the same projection was evaluated, so the contribution of the interpolating network to the original-label accuracy is not separated from that of the projection direction. These results illustrate that exact training interpolation does not imply generalization and that output-weight requirements depend on how the prescribed labels interact with the projected sample gaps.

## Experimental Data and Reproducibility

The `data/` directory contains the saved numerical measurements and figures generated by the five experiments, organized into corresponding `E1/` through `E5/` subdirectories.

These files include condition-number estimates, scaling fits, recurrence and perturbation measurements, projection statistics, floating-point error comparisons, and memorization results. They allow readers to cross-reference the numerical findings with the associated notebook implementations and mathematical interpretations.

The experiments were executed using Kaggle's computational environment. Each notebook documents its mathematical formulation, implementation, correctness checks, numerical results, interpretations, and experimental limitations.

Experiment E5 uses the official MNIST training and test splits through Torchvision; the underlying image dataset is not redistributed in this repository.

Some configurations exhibit severe ill-conditioning or floating-point limitations. Reliability flags and recorded numerical failures are preserved where available, and descriptive numerical fits should not be interpreted as independently proved asymptotic laws.

Statements labeled as propositions in the notebooks (the inverse-norm bounds in E2 and their consequences in E3 and E5) are proved; observed regularities, such as $\kappa_2\approx c/G(a)$ in E3, are empirical for the tested data.

## License

This repository uses separate licenses for its computational
implementations and original research materials.

### Source Code — MIT License

All original source code, including numerical implementations,
experimental procedures, visualization scripts, and executable
code cells within Jupyter notebooks, is licensed under the
[MIT License](LICENSE).

Users are permitted to use, modify, and redistribute the source
code under the terms of the MIT License.

### Research Materials — CC BY 4.0

All original research materials are licensed under the
[Creative Commons Attribution 4.0 International License](LICENSE-CC-BY-4.0).

These materials include:

- The research manuscript and its corresponding LaTeX source files.
- Original mathematical exposition, proofs, and derivations.
- Experimental analysis, interpretations, and written conclusions.
- Original figures, plots, tables, and visualizations.
- Markdown cells and mathematical discussions within Jupyter notebooks.
- Original experimental data compilations, where copyright applies.

Users are free to share and adapt these materials, provided that
appropriate attribution is given, a link to the license is included,
and any modifications are indicated.

### Academic Attribution

If you use this repository's implementations, mathematical analysis,
or experimental findings in your own research or academic work,
please cite the corresponding manuscript or repository.

### BibTeX Citation

Use this entry to cite the repository. [Citation metadata](CITATION.cff)

```bibtex
@misc{relu-memorization-numerical-stability,
  author = {Seneriches, IV, Candido Manuel},
  title  = {Numerical Stability and Memorization in Two-Layer {ReLU} Networks: Revisiting a Finite-Sample Expressivity Construction},
  url    = {https://github.com/CandidoS391/relu-memorization-numerical-stability}
}
```

### Third-Party Materials

All referenced publications, external datasets, software libraries,
and mathematical constructions originating from prior literature
remain subject to their respective licenses and applicable copyright
protections.

Copyright © 2026 Candido Manuel Seneriches IV.

## References

The following works provide the theoretical and numerical background for the experiments.

1. Appella, Simone, et al. "Equidistribution-based Training of Free Knot Splines and ReLU Neural Networks." *IMA Journal of Applied Mathematics*, 2026. [arXiv:2407.02153](https://arxiv.org/abs/2407.02153).

2. Bubeck, Sébastien, et al. "Network Size and Weights Size for Memorization with Two-Layers Neural Networks." *Advances in Neural Information Processing Systems*, 2020. [Paper](https://proceedings.neurips.cc/paper/2020/file/34609bdc08a07ace4e1526bbb1777673-Paper.pdf).

3. de Boor, Carl. "On Calculating with B-Splines." *Journal of Approximation Theory*, vol. 6, no. 1, 1972, pp. 50–62. [DOI](https://doi.org/10.1016/0021-9045(72)90080-9).

4. Higham, Nicholas J. "The Accuracy of Solutions to Triangular Systems." *SIAM Journal on Numerical Analysis*, 1989. [Paper](https://nhigham.com/wp-content/uploads/2023/08/high89t.pdf).

5. Higham, Nicholas J. *Accuracy and Stability of Numerical Algorithms*. 2nd ed., Society for Industrial and Applied Mathematics, 2002. [DOI](https://doi.org/10.1137/1.9780898718027).

6. Rahaman, Nasim, et al. "On the Spectral Bias of Neural Networks." *Proceedings of the 36th International Conference on Machine Learning*, 2019, pp. 5301–5310. [Paper](https://proceedings.mlr.press/v97/rahaman19a.html).

7. Yun, Chulhee, Suvrit Sra, and Ali Jadbabaie. "Small ReLU Networks Are Powerful Memorizers: A Tight Analysis of Memorization Capacity." *Advances in Neural Information Processing Systems*, 2019. [arXiv:1810.07770](https://arxiv.org/abs/1810.07770).

8. Zhang, Chiyuan, et al. "Understanding Deep Learning Requires Rethinking Generalization." *International Conference on Learning Representations*, 2017. [arXiv:1611.03530](https://arxiv.org/abs/1611.03530).
