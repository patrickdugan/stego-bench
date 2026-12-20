# From a bounded Jacobian to a bound on every pair

## Model and domain

The implementation is a minimal tied-depth transformer with one query, single-head scaled dot-product attention of head size one, residual updates, no layer normalization and a width-six tanh feedforward network. There is no dropout, external memory or step-dependent parameter. Let $h=(h_1,h_2)$ and write $z=(h_1,h_2,k,v)$. The initial query is $(a,b)$ and the read-only cache is $(k,v)=(w_K^\top(c,d),w_V^\top(c,d))$. All four inputs range over the two signs.

During each update the self slot has key and value $w_K^\top h,w_V^\top h$. A cache slot supplies its stored scalars. A prompt slot projects the fresh token $(p,0)$ with the same key and value weights. Use only the slots declared by the access condition. If $q=w_Q^\top h+b_Q$, the update and score are

$$
A=\frac{\sum_j e^{qk_j}v_j}{\sum_j e^{qk_j}},\qquad
s=h+w_O A,\qquad
h'=s+U^\top\tanh(W^\top s+b)+d_0,\qquad
\ell(h)=w_R^\top h+b_R.
$$

The score vector $G_H$ starts with $\ell(h_0)$ and includes one further score per update through visit $H$. The first score has index zero. No score is fed back to the model. The training target is $(a,b,c,c,c)$. Each fit minimized half mean squared error with backpropagation through the four updates using 1,200 full-batch Adam steps. The learning rate was 0.018 for 900 steps and 0.004 thereafter. Every fitted coefficient is rounded to the nearest multiple of $1/4096$ before verification. All seeds, including the poorly conditioned fits, remain in the record.

For a radius $r>0$ let $D_r$ be the union of the closed max-norm boxes centered on the 16 vectors $z$ with half-width $r$ in **every** coordinate. The input domain of the cache-only and replay measurements is $D_r$. The other serial conditions use $D_r\times\{-1,1\}$, with the prompt sign included in the max norm. This explicitly includes the opposite prompt at every center. The prompt is fixed along any one serial trajectory. The verifier treats it as a discrete input and differentiates only with respect to the four continuous coordinates. Replay fixes a common set of probe prompts for the compared states.

The optimal gain is the infimum of $\|G(x)-G(y)\|_\infty/\|x-y\|_\infty$ over distinct inputs on the stated domain. The proof covers the training-time visit-zero boundary and surrounding boxes. It does not extend those boxes to all points reachable at later visits.

## 1. Lower bound inside a box

Use [interval forward differentiation](model.py) to enclose every entry of the score Jacobian $J$ throughout a box. For any fixed candidate matrix $B$, let

$$
\beta=\|B\|_\infty,\qquad
\eta\ge\sup_{z\text{ in the box}}\|I-BJ(z)\|_\infty.
$$

The matrix norm is maximum absolute row sum. When $\eta<1$ and $\beta>0$, the segment between any two points in the box stays in the box. Integrating $I-BJ$ on that segment gives

$$
\|(x-y)-B(G(x)-G(y))\|_\infty\le\eta\|x-y\|_\infty.
$$

The triangle inequality gives a floor of $(1-\eta)/\beta$. This uses one fixed $B$ along the entire segment. A collection of nonsingular point Jacobians alone would not exclude folding.

[The verifier](bounds.py) proposes candidates from every four-row minor of the center derivative, using exact rational elimination on interval midpoints followed by rounding to integer multiples of $1/S$ with $S=2^{72}$. Unselected columns of $B$ are zero. Every candidate goes through the residual check. With numerators $e$ in units of $1/S^2$ for $\eta$ and $b$ in units of $1/S$ for $\beta$, the certified ratio is $(S^2-e)/(Sb)$. A singular proposal can be dropped safely. If none succeeds, the box stays unresolved. Fewer than four scalar readouts cannot give positive gain on a four-dimensional open box because the derivative then has a nonzero null vector.

## 2. Pairs from different boxes

Let $[L_{it},U_{it}]$ enclose score $t$ on box $i$. A lower bound on the score gap between any two such boxes is

$$
g_{ij}=\max_t\max(0,L_{it}-U_{jt},L_{jt}-U_{it}).
$$

An upper bound on their input distance is the larger of $\|z_i-z_j\|_\infty+2r$ and $|p_i-p_j|$, omitting the latter for observers with fixed experimental inputs. Use the ratio for every unordered box pair. A positive global lower bound requires all within-box bounds and all between-box bounds. The minimum is rounded **down** to a power of two. In the JSON, the exponent is stored and null means unresolved. A union with 16 boxes has 120 cross comparisons. With both prompt signs there are 32 boxes and 496 comparisons.

For the prompt-only condition the formula for $G$ drops the cache entirely. Keeping $h$ and $p$ fixed while changing only the stored key or value gives exactly the same scores. This establishes zero gain for that full state definition. The gain of a reduced two-dimensional state is a different question.

## 3. Independent ceilings on the best gain

At any center $x$, an arbitrarily small step along any nonzero continuous direction $u$ stays in the box. The derivative limit therefore gives

$$
\alpha^*\le\|J(x)u\|_\infty/\|u\|_\infty.
$$

The verifier applies candidate inverses to signed unit cube vertices, exploiting symmetry under sign reversal. It checks the resulting direction against **every** score row using outward bounds at the center. The smallest such upper bound is valid at every positive radius. The reported ceiling rounds **up** in units of $10^{-15}$. This upper bound does not require an invertible derivative. The test suite also checks an independently solvable linear example with negative coefficients.

At equal radius, if one observer's lower bound exceeds another's ceiling, their ordering holds for the actual optimal gains. Replay measures the ordered vector consisting of the initial score, the first cache-only score, the first scores under each fixed prompt with cache access, and the second cache-only score. Its four-update budget assumes the initial state can be saved exactly. The three-update prefix omits the final cache-only score.

## 4. Testing the proposed absence argument

Use the target logits $\pm1$ from training. For any matched task let $E$ bound the maximum absolute score error. For a uniform claim across the panel, $E$ must be at least the largest error seen at an aligned center. Compute a lower bound $E_0$ on that maximum directly from interval endpoints and an upper bound $A$ on the optimal gain using only the aligned centers. The neighborhood includes those centers even under the larger, opposed-prompt input contract. If $\alpha>0$ is a valid floor, then

$$
2E/\alpha \ \ge\ 2E_0/A.
$$

If $\alpha=0$, this route provides no finite bound. For $r=2^{-30}$ compare the right-hand side to an upper bound on the full input diameter, using the same box distance formula. Errors are rounded downward and the gain upward. The integer part of the resulting ratio is a conservative obstruction to the uniform proof. This finding applies to the max-norm target and this observer. It leaves room for class-specific bounds or a different safety property.

## 5. Integrity of the computation

[The scalar core](intervals.py) uses Python integers, directed division and fixed-point scale $S=2^{72}$. Positive exponentials use range reduction to $[0,1/2]$, then 18 Taylor terms beyond the constant. The omitted positive tail is bounded by $2/(2^{19}19!)<1/S$. Outward squaring restores the scale. Negative exponentials use reciprocals and the bound $e^{-72}<1/S$. Monotonicity gives tanh endpoints.

An early direct exponential interval overflowed on the widest pilot boxes. The final verifier uses each softmax probability's reciprocal form with differences of logits. A difference above 72 makes the reciprocal smaller than one tick. Its lower endpoint is then zero. Clipping the corresponding exponential in the denominator's lower estimate is conservative for the upper endpoint. No rows are discarded. The derivative uses

$$
dA=\sum_i p_i (dv_i+(v_i-A)\,d(qk_i)).
$$

The value enclosure is intersected with the convex hull of the values. After each visit the verifier also intersects the direct state enclosure with a center enclosure widened by the interval derivative with respect to the initial box times its radius. Each intersection contains the actual trajectory by the segment estimate.

[Lean](ObservableGain.lean) checks the row-sum and scaled integer arithmetic with the stated bounds as hypotheses, the effect of adding observations, an obstruction from equal scores, the fixed versus changing prompt distinction, and the diameter comparison. The proofs of segment integration, the analytic tail estimates, the Python execution and the actual trained parameter tensors are outside that kernel check. The [test suite](test_gain.py) exercises finite matrix controls, interval endpoints, source masks, sign comparisons and receipt consistency. The complete replay regenerates every record, including failures to certify.
