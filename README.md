# Biweekly Report 4

## Candido Seneriches IV

**Numerical Stability and Memorization in Two-Layer ReLU Networks: Revisiting a Finite-Sample Expressivity Construction**

This report investigates the numerical reliability of finite-sample memorization in two-layer ReLU neural networks, building upon the constructive interpolation framework associated with Zhang et al. (2017). Although a network can theoretically interpolate arbitrary labels on a finite collection of suitably distinct inputs, the practical realization of this capability depends on numerical conditioning, parameterization, sample geometry, and floating-point precision.

Five Jupyter notebooks examine these factors through controlled numerical experiments, connecting neural-network expressivity with numerical linear algebra, approximation theory, and statistical generalization. Together, they investigate the distinction between the mathematical existence of an interpolating network, its computational accuracy, and its ability to make useful predictions on unseen data.

## Jupyter Notebooks

### E1_conditioning_scaling.ipynb — Conditioning and Scaling

This experiment investigates how the spectral condition number of a two-layer ReLU interpolation matrix depends on sample count, projected input spacing, and hidden-neuron bias placement. Using uniform and nonuniform synthetic datasets, the experiment varies the bias parameter $t$ and estimates condition-number growth through singular-value decomposition.

The results reveal distinct scaling behaviors. For $t=0.5$, fitted condition numbers exhibit approximately cubic growth over the tested range, whereas $t=0.7$ and $t=1.0$ exhibit approximately quadratic growth. The $t=0.3$ configuration produces substantially faster growth, eventually exceeding the numerical resolution of reliable floating-point estimates. These findings illustrate how different parameterizations of the same theoretically invertible construction can exhibit markedly different numerical sensitivity.

### E2_stability_bounds.ipynb — Recurrence Stability and Perturbation Bounds

This experiment investigates the recurrence governing the output weights of the ReLU interpolation network and its relationship to numerical sensitivity. The recurrence identifies three regimes determined by the bias parameter: amplification for $t<1/2$, marginal propagation for $t=1/2$, and damping for $t>1/2$.

The analysis establishes bounds on the infinity norm of the inverse interpolation matrix and examines their numerical behavior using controlled sample spacing and alternating labels. Perturbation experiments demonstrate how small changes in prescribed labels can produce substantially different changes in output weights. The results connect the conditioning observed in E1 to the underlying recurrence structure while distinguishing mathematical sensitivity from floating-point solution accuracy.

### E3_projection_geometry.ipynb — Projection Geometry and Conditioning

This experiment investigates how projecting multidimensional observations onto a single axis influences the numerical conditioning of the resulting ReLU interpolation matrix. Using a fixed synthetic dataset in six dimensions, it compares random projections, principal component analysis (PCA), class-mean directions, and a best-of-$K$ random-search strategy that favors larger normalized minimum projected gaps.

The results demonstrate a substantial association between projected sample separation and matrix conditioning. The spacing-based random-search strategy generally produces more favorable conditioning than the baseline strategies in the tested configurations. Meanwhile, PCA illustrates that maximizing projected variance does not necessarily prevent closely spaced observations or poor conditioning. The experiment highlights the importance of data representation and shows that projection objectives need not coincide with numerical stability objectives.

### E4_floating_point_accuracy.ipynb — Floating-Point Accuracy

This experiment investigates how finite-precision arithmetic affects the computation and evaluation of theoretically exact ReLU interpolation networks. It compares Float32 and Float64 implementations using direct triangular substitution and recurrence-based weight calculations, alongside high-precision reference solutions.

The analysis distinguishes the ideal mathematical interpolation problem from the matrix actually represented in floating-point arithmetic. Relative weight errors, interpolation residuals, and explicit network-evaluation errors reveal substantial differences between precision formats and bias-placement regimes. In the strongly amplifying regime, numerical accuracy deteriorates rapidly as sample count increases, even though a unique exact solution continues to exist. These findings demonstrate that mathematical interpolability does not guarantee accurate finite-precision computation.

### E5_label_structure.ipynb — Label Structure, Memorization, and Generalization

This experiment investigates how the arrangement of training labels influences the output weights and predictive behavior of a two-layer ReLU interpolation network. Using binary MNIST classification of handwritten digits 3 and 8, it compares original labels against randomly shuffled alternatives while holding the interpolation matrix fixed within each projection seed.

Both original and shuffled label configurations achieve accurate training interpolation. However, shuffled labels generally produce more adjacent label transitions and exhibit substantial variation in output-weight magnitudes. Despite comparable memorization success, the original-label configurations achieve approximately 82–84% test accuracy, while shuffled-label configurations generally perform near chance level. These results illustrate that exact training interpolation does not imply generalization and that output-weight requirements depend on the structure of the prescribed labels.

## Experimental Data and Reproducibility

The `data/` directory contains the saved numerical measurements and figures generated by the five experiments, organized into corresponding `E1/` through `E5/` subdirectories.

These files include condition-number estimates, scaling fits, recurrence and perturbation measurements, projection statistics, floating-point error comparisons, and memorization results. They allow readers to cross-reference the numerical findings with the associated notebook implementations and mathematical interpretations.

The experiments were executed using Kaggle's computational environment. Each notebook documents its mathematical formulation, implementation, correctness checks, numerical results, interpretations, and experimental limitations.

Experiment E5 uses the official MNIST training and test splits through Torchvision; the underlying image dataset is not redistributed in this repository.

Some configurations exhibit severe ill-conditioning or floating-point limitations. Reliability flags and recorded numerical failures are preserved where available, and descriptive numerical fits should not be interpreted as independently proved asymptotic laws.

## Research Paper

**Numerical Stability and Memorization in Two-Layer ReLU Networks: Revisiting a Finite-Sample Expressivity Construction**

An accompanying LaTeX research manuscript is being developed to consolidate the mathematical framework, theoretical bounds, experimental findings, and broader implications of the five notebooks.

The manuscript will examine how parameterization, projection geometry, floating-point precision, and label structure influence the practical realization of finite-sample neural-network memorization.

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