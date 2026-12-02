# Hamilton grouping: precise symmetries and reconstruction error

2026-11-28. Checked explanation, not a claim of a novel theorem. Convention:
the right-Hamilton matrix H(q) implemented in `src/models/quaternion_conv_torch.py`.
For proofs, put each unit's four coordinates next to each other; the repository
uses component-blocked order, related by a fixed permutation. All conclusions
must be transformed consistently between these layouts.

## Question and scope

When does changing input grouping preserve the **entire** class of admissible
linear maps? This differs from equality of two particular fitted predictions,
joint input/output relabeling, and function preservation through BN/ReLU.

Let H(m,n) be the real 4m by 4n matrices with arbitrary Hamilton 4 by 4 blocks,
m,n >= 1. Convolution has such a block at every spatial offset. Output
coordinates, multiplication convention and retained scalar set are fixed.

## Proposition 1: unsigned input-only permutations

For an unsigned permutation P of 4n coordinates,

    H(m,n) P = H(m,n)

if and only if P reorders whole units, keeping all four component roles intact.

Proof. Choose A in H(m,n) whose only nonzero block is I at one output/input
unit pair. The four nonzero rows of AP are the corresponding four rows of P.
In a Hamilton block, all rows have equal squared norm ||q||^2. Since P has
exactly one unit entry per selected row, any nonzero block of AP must contain
one entry of magnitude one in each of its four rows. Thus these four entries
must lie in one destination unit. This holds for every input unit, so P is
block-monomial with four-by-four permutation blocks. A Hamilton matrix with
only nonnegative entries has zero imaginary coefficients: each nonzero
imaginary coefficient appears with both signs. Its diagonal is constant;
therefore the only unsigned permutation block in this family is I. Conversely,
reordering whole blocks merely reorders arbitrary quaternion coefficients.
Multiplication by the inverse permutation gives equality, not just inclusion.

This is a family-wide statement. A particular zero/degenerate kernel, redundant
data or special activation subspace can admit extra exact equivalences.
It does not prove intact groups minimize reconstruction after channels are
omitted, and does not prove a trained network needs semantic quaternion units.

## Proposition 2: signed input-only permutations

For signed permutations, the same row-norm argument forces one destination
unit per original unit. The nonzero block must lie in H(1,1), with one entry
of magnitude one per row. Since its coefficients are its first column, exactly
one coefficient is +/-1 and the rest zero. Hence the preserving group consists
of unit permutations and independent Hamilton blocks for +/-1,+/-i,+/-j,+/-k.
The converse follows from closure of quaternion multiplication (the right-action
representation reverses composition order but remains closed). For n units,
there are n! times 8^n such signed input symmetries.

This is not generally a split-ReLU symmetry. Signed coordinate changes need
not commute with ReLU; copied scalar BN parameters do not repair that identity.
Unsigned whole-unit reordering does commute with componentwise ReLU, and with
BN when its affine parameters and running statistics are reordered. Adjacent
Hamilton weights must be relabeled consistently. Dropout is distributionally
equivariant with coordinate-exchangeable masks, not automatically pathwise
identical under a fixed unpermuted random mask. Residual branches must also be
transformed consistently; internal hidden-unit reordering leaves the shortcut
unchanged. This does not license arbitrary network-wide relabeling.

## Joint input/output changes are different

For one unit, cyclically relabeling i,j,k on both input and output preserves
H(1,1), although it is not an input-only symmetry. Swapping i and j alone
under conjugation does not preserve the entire family. Enumeration finds 12
of 24 unsigned simultaneous permutations preserve it; this note does not
generalize that finite count to arbitrary independently relabeled layers.
Thus universal input-only restrictions cannot be used as a theorem against
all joint reparameterizations.

## Projection, statistics and a fixed-consumer bound

For four selected producer rows, let v_s be the quaternion coefficient vector
implied by assigned role s after undoing that role's signed permutation. Each
row map is an isometry, so ordinary least squares gives

    v_bar = (v_0+v_1+v_2+v_3)/4,
    kernel_SSE = sum_s ||v_s-v_bar||^2.

This is the existing Frobenius projection, not a new solver. Zero residual
means these selected rows are representable by that compact producer. It says
nothing alone about their importance to the task.

Consider a fixed eval-BN affine map with scale diagonal D and offset b,
h(x)=ReLU(DWx+b), h_hat(x)=ReLU(DW_hat x+b), and a fixed downstream linear
operator B. Write Delta=W_hat-W and the **uncentered** moment M=E[xx^T]. Then

    ||B(h_hat-h)||_L2
      <= ||B||_2 sqrt(tr(D Delta M Delta^T D^T))
      <= ||B||_2 ||D||_2 sqrt(lambda_max(M)) ||Delta||_F.

Proof: submultiplicativity for B, 1-Lipschitz coordinatewise ReLU, then
E||D Delta x||^2=tr(D Delta M Delta^T D^T). The second inequality uses the
spectral upper bounds of the positive semidefinite moments. Negative BN scales
are allowed; the same fixed affine transformation must be used on both sides.
This is a standard perturbation bound. It depends on the input statistics,
BN scale and downstream sensitivity; equal kernel SSE need not imply equal
feature or output error. A bound can be loose and is not a ranking guarantee.

For convolution, use unfolded input patches x_p and a sum over output spatial
positions p. With M_p=E[x_p x_p^T], the first bound becomes
||B||_2 sqrt(sum_p tr(D Delta M_p Delta^T D^T)). Here Delta is the stored
flattened patch kernel and B is the finite downstream convolution/operator.
Equivalently use full finite convolution matrices. A single averaged patch
moment requires the factor equal to the number of output positions. Raw kernel
SSE is not the Frobenius norm of the full image operator without spatial factors.

If the reference output is Y, triangle inequality gives

    ||Y-B h_hat||_L2 <= ||Y-B h||_L2 + ||B(h_hat-h)||_L2.

It is not a nonnegative additive decomposition of fitted MSE. Replacing B by
a newly fitted consumer, changing BN statistics or supervised repair changes
the problem; the fixed-B bound must not be presented as a held-out guarantee
for those interventions.

## Why better feature reproduction can worsen refitted predictions

Take two samples and one retained scalar feature h=y=(1,0). Candidate z_1=(2,0)
has feature SSE 1 but zero output SSE after fitting a scalar consumer a=1/2.
Candidate z_2=(1,0.1) has much smaller feature SSE 0.01, but the best scalar
consumer leaves output SSE 1/101. Thus feature-distance ordering and refitted
output-error ordering disagree even in unrestricted ordinary least squares.
This is an illustrative mathematical counterexample, not a quaternion model
experiment or a complete causal explanation of the measured 4/12 reversals.
The bound above is not violated: it holds for a fixed B and does not assert
that either bound orders the two realized errors.

## Checks and literature boundary

[Executable checks](../scripts/check_hamilton_grouping_math.py) enumerate all
24 unsigned and 384 signed one-unit input permutations, 24 unsigned simultaneous
permutations, and all 40320 unsigned two-unit input permutations. They also
check 100 deterministic empirical perturbation bounds and the refit/ReLU
counterexamples. Results and source/version hashes are stored in
[checks.json](../results/hamilton_grouping_math/checks.json). Finite checks do not
replace the arbitrary-width proofs above.

Canonical background: GaudetMaida2018DeepQuaternion and
Comminiello2024InductiveBiases for quaternion sharing/conventions, Kim2020 for
conditions on compensation through ReLU, VieiraValle2022ELM for hypercomplex
least squares, He2017ChannelPruning for reconstruction after pruning.
The primary Gaudet author record (https://arxiv.org/abs/1712.04604) was located
in the targeted 2026-11-28 search. No exact predecessor for these propositions
was exhaustively ruled out. Standard matrix closure, projection and Lipschitz
arguments are explanatory contributions here, not priority claims. No new
training, test inference, general equivalence or performance gain follows.

## Implication for the paper

There is a precise architectural obstruction to arbitrary input-only mixing;
it exists independently of learning. This explains why random mixing is not
on its own a useful pruning baseline. Repair and changing-set selection remain
empirical questions, answered by the separately frozen experiments. The present
mathematics improves precision but does not establish a novel theory that alone
resolves the contribution objection.
