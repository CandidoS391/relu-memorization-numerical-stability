# Biweekly Report 4

## Candido Seneriches IV

This report investigates the numerical stability of finite-sample memorization in two-layer ReLU neural networks, building upon the interpolation construction presented by Zhang et al. (2017). Although this construction guarantees that a network can interpolate arbitrary labels on a finite collection of distinct inputs, the numerical reliability of computing the required weights depends on the interpolation matrix, its parameterization, and the data being memorized. Five experiments investigate these properties through numerical linear algebra, floating-point arithmetic, and machine learning datasets. An accompanying LaTeX research paper develops the mathematical framework and discusses the findings.

### E1_conditioning_scaling.ipynb

This notebook investigates how the condition number of the ReLU interpolation matrix changes with the number of training samples, the spacing between projected inputs, and the placement of hidden-neuron biases. By varying the bias parameter $t$, the experiment examines three predicted stability regimes: $t>1/2$, $t=1/2$, and $t<1/$). The results are used to investigate polynomial versus potentially exponential condition-number growth, while identifying numerical estimates that become unreliable due to finite-precision limitations.

### E2_stability_bounds.ipynb

This notebook investigates the recurrence governing the output weights of the interpolating ReLU network. The experiment analyzes how the recurrence's amplification factor changes with bias placement and evaluates theoretical bounds on the infinity norm of the inverse interpolation matrix. Numerical comparisons between recurrence-based solutions and direct triangular substitution help examine how mathematical sensitivity, perturbations to labels, and computational accuracy are related.

### E3_projection_geometry.ipynb

This notebook investigates how the choice of projection direction affects the numerical properties of a ReLU interpolation problem. Using synthetic multidimensional data, the experiment compares random projections, principal component analysis (PCA), class-mean directions, and best-of-$K$ random projections. The resulting projected sample gaps and interpolation matrix condition numbers are analyzed to determine how the geometry of the input data influences numerical conditioning.

### E4_floating_point_accuracy.ipynb

This notebook investigates how floating-point precision affects the computation and evaluation of an interpolating ReLU network. Float32 and Float64 implementations are compared using triangular substitution and recurrence-based weight calculations. The experiment measures interpolation residuals, neural-network forward-pass errors, and differences between computed weights and high-precision reference solutions. Separate reference problems distinguish errors relative to the ideal mathematical construction from errors relative to the represented floating-point system.

### E5_label_structure.ipynb

This notebook investigates the relationship between label structure, memorization, and generalization using binary MNIST classification. A two-layer ReLU network is constructed to interpolate examples of handwritten digits 3 and 8, with comparisons between their original labels and randomly shuffled training labels. The experiment examines output-weight magnitudes, label transitions, interpolation accuracy, and test classification performance. These comparisons investigate whether the structure of meaningful labels affects the numerical requirements of memorization, while distinguishing successful training interpolation from generalization to unseen data.

### Research Paper

**Numerical Stability and Memorization in Two-Layer ReLU Networks: Revisiting a Finite-Sample Expressivity Construction**

The accompanying LaTeX manuscript develops the theoretical formulation of the interpolation problem, presents the five numerical experiments, and examines their implications for neural-network memorization and numerical stability.

### References

The experiments in this repository draw on the following research papers concerning neural-network expressivity, memorization capacity, numerical conditioning, and the accuracy of triangular linear systems.

Appella, Alessandro, et al. "Equidistribution-based Training of Free Knot Splines and ReLU Neural Networks." https://arxiv.org/abs/2407.02153.

Bubeck, Sébastien, et al. "Network Size and Weights Size for Memorization with Two-Layers Neural Networks." *Advances in Neural Information Processing Systems*, 2020. https://proceedings.neurips.cc/paper/2020/file/34609bdc08a07ace4e1526bbb1777673-Paper.pdf.

Higham, Nicholas J. "The Accuracy of Solutions to Triangular Systems." *SIAM Journal on Numerical Analysis*, 1989. https://nhigham.com/wp-content/uploads/2023/08/high89t.pdf.

Yun, Chulhee, Suvrit Sra, and Ali Jadbabaie. "Small ReLU Networks Are Powerful Memorizers: A Tight Analysis of Memorization Capacity." *Advances in Neural Information Processing Systems*, 2019. https://arxiv.org/abs/1810.07770.

Zhang, Chiyuan, et al. "Understanding Deep Learning Requires Rethinking Generalization." *International Conference on Learning Representations*, 2017. https://arxiv.org/abs/1611.03530.