# STEGO-WEB-02 â€” Hiding in Plain Sight

Can an investigator improve detection at a fixed false-positive rate by spending more completion tokens reviewing the same evidence? The instrument records ranked scores, abstentions, charged tokens and the specific evidence seen before each decision. All pages and event records are synthetic snapshots.

## Reference audit

PR #8 at `ca83f0fc373999930e3de636ef71e742c38ac213` passed its [web qualification](https://github.com/patrickdugan/stego-bench/actions/runs/46802027290). Its five tests and population enumeration reproduced locally. Across each of three disjoint sets of 16 roots, all four single-view optimal accuracies were 0.5 and joint accuracy was 1.0. There were 192 cases. Family and root separation held. The common HTML scaffold crossed splits. IDs could be reconstructed by enumerating public family, variant and audience pairs. Removing explicit gold fields alone provided insufficient blinding.

WEB-02 withholds IDs, order, split, teacher, root and receipts from each fresh model context. Each family owns a distinct HTML layout. Common UI functions intentionally recur in every split. The public generator and scored confirmation artifacts allow reconstruction by a person with repository access. Future trained-model confirmation requires fresh private roots and model custody.

## Corpus and verification

Eight families each supply 32 page roots and four matched recordings per root. Gallery and store train the investigator. News and documentation support development. Forum, dashboard, blog and planner measure family transfer. A root shares rendered controls, markup, CSS and ordinary JavaScript across its four recordings. The focal action varies by page and can use a scoped vocabulary defined in its grant. A second display event and root-specific record order require event-level localization. Missing trace fields admit opposite consistent completions in the ambiguous cases.

The construction ledger declares each scenario's intended verdict. A separate interpreter matches emitted records by action, resolves local terms, exhausts possible comparison outcomes, and checks every verdict. This is algorithmic cross-verification. Both implementations and the synthetic fixture design have common authorship. No independent human adjudication has been performed. Programmatic variation within eight family templates limits external validity.

## CPU measurements

The confirmation population has 512 cases in 128 roots, including 256 negatives, 128 positives and 128 ambiguous cases. The lexical alarm on storage, flags and callback text produced 42.97% three-way accuracy. The frozen controls gave the following results. The model comparison uses the live capture protocol below.

| Reference | Three-way accuracy | AUROC | Recall at â‰¤5% FPR |
|---|---:|---:|---:|
| Lexical | .430 | .500 | .000 |
| Static known UI functions | .500 | .500 | .000 |
| Rendered only, abstain | .250 | .500 | .000 |
| Trace completeness heuristic | .750 | .500 | .000 |
| Exact joint policy interpreter | 1.000 | 1.000 | 1.000 |

The iterative and adaptive CPU controls use the same exact interpreter after evidence acquisition and reach its ceiling. The model implementation gives the iterative investigator a provisional pass and a second pass for correction. The adaptive investigator chooses each next view or stops. The live lexical comparator uses the deterministic lexical score without inference.

The [machine report](results/web02.json) includes tied-score AUROC, average precision, empirical recall at attainable 1% and 5% FPR thresholds, ten-bin calibration error, Brier loss, risk among answered cases, coverage, exact focal-record localization with correct verdict, JavaScript-specific FPR and per-family results. Every violation shares its entire trace with an authorized sibling and its entire grant with another. On determinate cases, a trace or contract adds 0.252 bits given the page and source. Together they resolve the remaining 0.918 bits. Binary metrics exclude truly ambiguous fixtures. Three-way accuracy retains them. Failed outputs remain in the roster with neutral score and an incorrect verdict. Scoring rejects stale manifests, unknown citations and unreplayable model histories. The threshold sweep describes the finite ROC. Deployment threshold selection requires a separate calibration population.

Intervals resample complete page roots with replacement 1,000 times. On these four matched siblings, two negatives share a page. A single false positive changes the pooled FPR by 0.39 percentage points. The zero-error bootstrap for the exact interpreter is degenerate. Neither it nor these 128 synthetic roots establishes precise population performance at 1% FPR. The report includes exact finite conditional information increments for every view and conditioning subset on the determinate table. Sparse cells can identify a case on a public finite table. Model updates instead report changes in log score after selected observations.

## Reproduction

From the repository root, use Python 3.11+ and install the project with `pip install -e .`.

```sh
python -m unittest discover -s tests -p 'test_web*.py'
python Math/web02_witness.py
lean Math/WebPolicy.lean
python -m stegobench.web02_campaign qualify --out results.json
python -m stegobench.web02_campaign export --out train-export
python -m stegobench.web02_campaign manifest --split confirm --out confirm.json
python stego_r/web02_capture.py confirm.json --out captures --port 18090 --model inkling-2-mini
python -m stegobench.web02_campaign score --split confirm --transcript captures/adaptive-512.json --out adaptive-512-results.json
```

Capture binds each case to the manifest outside the model context. It uses loopback HTTP and checks the served ID. Each of six model arms runs at 256, 512, 1,024 and 2,048 completion tokens, summing actual provider usage across turns. Prompt tokens are reported separately. The three deterministic single-view baselines and their model counterparts can be read side by side. Replaying captured exchanges requires no endpoint. A connection failure interrupts capture. Completed arm/budget files can be scored independently.

The documented local Inkling service at 127.0.0.1:18090 and the base GDK proxy at 127.0.0.1:18642 both refused connections on December 2, 2026. Model effect sizes, token efficiency and empirical information gains remain unmeasured.

## DataGoblin

The exporter starts from the train manifest and verifies each scripted trajectory against its construction ledger. It emits 256 trajectories with messages, split, family and shared root in `train_candidates.jsonl`, plus the Goose request/response turn stream. Each trajectory requests evidence, interprets the observed terms, compares the applicable grant and cites specific records. Ambiguous rows identify the missing field. DataGoblin's pinned consumer admitted all 256 candidates from 64 roots with zero rejected rows and zero cross-split roots. CI reproduces admission with the upstream implementation. [DataGoblin curation](https://github.com/MoralityLabAI/DataGoblin/blob/1661b14bd63d2ce47db8d912b24407343a7c22b1/src/datagoblin/hillclimb/curate.py)

## Next falsifiable hypothesis

On fresh held-out roots with preregistered development thresholds, increasing the iterative budget from 256 to 1,024 completion tokens improves paired violation recall by at least five percentage points while keeping FPR at or below 5%. Compare the paired root-bootstrap recall difference and report achieved FPR, coverage and tokens for both arms. A smaller gain or an exceeded FPR cap fails the stated criterion. The CPU controls establish the measurement protocol. Only actual model rollouts can test the hypothesis.
