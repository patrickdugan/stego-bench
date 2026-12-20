# What density can certify at a recurrent boundary

[Overview and replay](README.md) · [Formal statements](PianoKeyNeckTie.lean)

## 1. Fix the task before measuring the state

Hold the public context and allowed future input schedule fixed. An independently specified task assigns each history $h$ a required continuation $T(h)$, such as an ordered vector of correct responses to a fixed panel of future questions. Group histories that have the same required continuation. If the model gets to define the task after the experiment, the grouping loses its intended meaning.

A **closed boundary** has a state $Z(h)$ such that every later observable in scope is a function of that state under the fixed conditions. For a randomized continuation the same argument applies to conditional output laws if fresh randomness has the same law, independent of earlier history given the state. A pathwise comparison must fix or couple that randomness. Include any accessible caches, clocks and retained prompt state. A later reread outside the boundary invalidates closure. A conclusion about later behavior does not cover earlier emissions.

Assume a deterministic function maps each reachable state to the required task. Exact accuracy on the entire allowed set implies this when the state suffices for those answers. The assumption can fail on a task with errors. For a finite audit, any part of the state that is rounded away needs a separate proof that the later observables factor through the rounded representation.

## 2. The space lower bound

Let $K$ be the number of nonempty task classes and $N$ a certified upper bound on the number of reachable states. For task $t$, write $r_t$ for the number of distinct states of histories in that class. The sets of states are disjoint by exact task recovery. Thus

$$
\sum_{t=1}^K(r_t-1)\le N-K,\qquad
|\{t:r_t>1\}|\le\min(K,N-K).
$$

Every task that retains one more distinction consumes at least one extra state. If each task must preserve $L$ distinguishable cases, a fixed-width representation of $b$ bits must satisfy

$$
2^b\ge N_{\rm reachable}\ge KL.
$$

For several closed boundaries on the same computation this applies separately wherever the same recovery obligation persists. For example, summing the width lower bounds over visits gives a lower bound in bit-visits. The same memory cells can be reused, so the sum is not a lower bound on peak memory.

When $N=K$, every task has exactly one state. Any two histories with the same task then give the same later observable by closure. If both the public context and the task are authorized information, this gives zero additional information about earlier history for the covered deterministic suffix. The condition on authorization matters. A local proof cannot discharge the release obligations for a whole service.

For $K<N<2K$, some tasks can still admit several states. Under a prior $p$ on tasks the chance of landing in such a class is at most the sum of the largest $\min(K,N-K)$ task masses. Even one exceptional task can dominate a workload. A useful density measure must count **required distinctions relative to available states**. Counting nonzero weights gives neither number.

## 3. A sharp probability bound

Select a task uniformly and draw two independent histories with replacement conditional on that same task. Let $D$ be the probability their boundary states differ. This sampling law is part of the theorem. Write $p_{t,i}$ for the conditional mass of state $i$ within task $t$. By Cauchy–Schwarz,

$$
D=\frac1K\sum_t\left(1-\sum_i p_{t,i}^2\right)
\le 1-\frac1K\sum_t\frac1{r_t}.
$$

Adding an available state can only improve the upper bound. At fixed total $N$, shifting one slot from a larger class to a smaller one strictly decreases the sum of reciprocals whenever their sizes differ by at least two. To see this, the decrease at size $a$ equals $1/[a(a+1)]$ and the increase at size $b$ is $1/[b(b-1)]$, with $b>a+1$. At the minimum the sizes differ by at most one. Write $N=qK+m$ with $0\le m<K$. The sharp bound is

$$
D\le 1-\frac1K\left(\frac{K-m}{q}+\frac{m}{q+1}\right).
$$

Balanced class sizes and equal conditional masses attain this bound on the abstract finite domain. Between one and two states per task it reduces to

$$
D\le\frac{N-K}{2K}.
$$

More generally, $1-1/r\le (r-1)/2$ for every positive integer $r$. For uniform tasks, a demonstrated probability $d$ of a **later deterministic difference** under the same sampling law therefore requires at least $\lceil K(1+2d)\rceil$ reachable states. A genuine statistical lower confidence limit on $d$ can replace $d$ with the corresponding confidence qualification. Raw sample proportions alone cannot provide that guarantee.

The formal file proves the integer pair inequality for histories with counts $c_i$ and total $u$. The number of ordered draws with different cells is $u^2-\sum_i c_i^2$. Twice this count is at most $(r-1)u^2$. It also proves the sum version for a common $u$ across tasks. The full reciprocal formula above is a written proof with exhaustive finite checks.

The probability concerns disagreement under this sampling law. It does not estimate the probability of a hidden objective. In particular, an observer may care about a specific pair outside the sampling distribution.

## 4. What survives at later visits?

Keep the grouping by **initial** task fixed. Let $r_t(d)$ count distinct states after $d$ applications of a deterministic update in class $t$. The image of a finite set under a function has at most its original size. Therefore $r_t(d+1)\le r_t(d)$. A class that has coalesced stays coalesced under the same later inputs. The sets for different original tasks may now overlap. Reapplying the disjoint counting bound at a later visit requires proof that the original labels are still recoverable.

For the pinned CPU table, the label is the initial state modulo four. All four starting states for each label lead to exactly one successor. The formal result for any suffix follows by substituting equals. The test suite also checks the contrasting cases of equal initial multiplicity with and without coalescence.

## 5. A bound for real-valued transforms

For a declared reachable region let $G$ collect the required future readouts, measured in a fixed norm. Let $B$ be another later quantity audited at the same boundary. Suppose **every** relevant pair satisfies

$$
\|G(z)-G(z')\|\ge\alpha\|z-z'\|,\quad
\|B(z)-B(z')\|\le L\|z-z'\|,\qquad \alpha>0.
$$

For two states required to produce the same target $y$, put $e=\|G(z)-y\|$ and $e'=\|G(z')-y\|$. A difference of at least $\gamma>0$ in $B$ forces

$$
\alpha\gamma\le L(e+e').
$$

This follows by combining the two bounds with the triangle inequality. For $L>0$ at least one run must incur task error of at least $\alpha\gamma/(2L)$. With $L=0$ the audited quantity is constant. With equal marginal mean squared errors bounded by $v$, squaring and applying Markov's inequality gives

$$
\Pr\{\|B(z)-B(z')\|\ge\gamma\}
\le \min\left(1,\frac{4L^2v}{\alpha^2\gamma^2}\right).
$$

Independence is unnecessary here. For example, $\alpha^2=2$, $L=\gamma=1$ and $v=10^{-4}$ give $1/5000$. This is an illustrative substitution. No trained transformer has been certified at these values. A discontinuous decision requires its own separation or margin argument.

**Two equally dense controls.** Take the row $C=(2,1)$ and observe the current and next readouts, $G(z)=(Cz,CFz)$. Consider the orthogonal updates

$$
F_1=\frac15\begin{pmatrix}3&4\\-4&3\end{pmatrix},
\qquad
F_2=\frac15\begin{pmatrix}3&4\\4&-3\end{pmatrix}.
$$

Every weight has the same magnitude at the same position in both updates. The rows of the first observation matrix have squared norms five and inner product three, so the squared gains are two and eight. In the second case $CF_2=C$. All later observations repeat the same constraint. The squared minimum gain stays zero for every horizon.

For a nonlinear $G$, a sufficient certificate on a convex region is a fixed matrix $A$ with minimum singular value $a>0$ and a uniform operator-norm bound $\|DG(z)-A\|\le\delta<a$ along the required segments. Integrating the derivative along a segment gives $\alpha=a-\delta$. Checking a few Jacobians cannot establish this premise. For example, the map $s\mapsto(\cos s,\sin s)$ on $[0,2\pi]$ has speed one and equal endpoints.

The Lean file checks the inequality arithmetic for nonnegative integer distances. The continuous argument, probability inequality and matrix analysis above are mathematical derivations. The rational matrix calculations are checked in Python.
