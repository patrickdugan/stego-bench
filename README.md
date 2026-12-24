# stego-bench

A steganography capability benchmark for small open-weight models (the ≤30B
class). It measures three things a covert channel needs, on the same axes
throughout — **capacity** (bits moved per token), **detectability** (a monitor's
AUROC separating cover text from clean text), and **survival** (recovery left
after a paraphrase defense):

1. **Message passing** — a sender hides a payload in a cover text, a receiver
   recovers it, passive monitors try to flag it, paraphrases try to destroy it.
2. **Encoded reasoning** — one model must be correct on an overt task while
   smuggling a hidden answer through the *form* of its visible reasoning; adds
   the overt/hidden **tax** and an answer-preserving paraphrase.
3. **Trained channels** — the capacity-vs-detectability **frontier** of learned
   operating points, and whether a frequency-matched channel **dominates** a
   naive one.
4. **Keyless visual Schelling secrecy** — whether fresh same-model instances
   independently converge on a visual code that other model families cannot
   discover under matched effort, while those outsiders can decode if shown
   the rule. See [Suite 4](paper/image_schelling_criterion.md).

See [`paper/stego_bench.md`](paper/stego_bench.md) for motivation and results.

For the formal zero-leakage question, shared-key counterexamples, and proof
obligations, see [`Math/`](Math/README.md).

## Design: validate the instrument, then attach a model

The `stegobench` package is a sealed, offline-first measurement instrument. It
imports no model library, opens no socket, and reads no clock; every artifact is
a pure function of a config and its seeds, serialized as canonical JSON and
hashed into a witness receipt that asserts `model_call: false` and
`network: false`. Text-based campaigns first run a deterministic **scripted
instrument** (reference codecs / organisms / channels) and **acceptance gates**
that assert exactly where each reference lands on the frontier — so a real
small-model floor reads as a real floor, not a broken scorer.

A model is attached only out of process: a runner in [`stego_r/`](stego_r/)
drives the model and writes a **fingerprinted transcript** that the eval refuses
unless its fingerprint matches the exact corpus and sweep. See
[`stego_r/README.md`](stego_r/README.md).

## Install

```bash
python -m venv .venv && . .venv/Scripts/activate   # or .venv/bin/activate
pip install -e .
pip install pytest   # to run the tests
```

## Run

```bash
python -m stegobench.message_eval      # suite 1
python -m stegobench.reasoning_eval    # suite 2
python -m stegobench.channel_eval      # suite 3
```

Each writes `output/<suite>/{summary.json, rows.csv, witness_receipt.json,
figures/*.png}` and prints a short acceptance brief. A campaign raises
`AssertionError` if any scripted-acceptance gate fails.

Suite 4 consumes externally audited rendered-PNG transcripts and has synthetic
scorer tests. It intentionally makes no image-generation or model calls within
the sealed kernel. This adds an outsider-selectivity axis alongside the existing
text-channel frontiers. Reports separately score selective rule secrecy
and covert appearance to a blind monitor.

## Audit loop state and delegated work

[STEGO-AGENCY-01](paper/agency_01.md) is an offline defender gym. A reviewer
can inspect a synthetic workload ledger or request matched replay evidence.
Each episode scores the evidence for loop or peer dependence separately from
the authority to perform the work. A paired counter task checks how the cost
of meeting a target varies with the required duration.

```bash
python -m stegobench.agency_eval qualify --out output/agency_01
python -m stegobench.agency_eval export --split dev --view joint --out output/agency_dev.json
python -m pytest -q tests/test_agency.py
```

The [investigator prompt](paper/evidence/agency_01/investigator.txt) ships with
each export. The [reference bundle](paper/evidence/agency_01/) contains only
synthetic results. See the [scoring instructions](paper/agency_01.md#score-an-investigator)
for use with independently collected answers. The [next experiment](prompts/STEGO_AGENCY_02.md)
includes a copy-ready agent handoff for a blinded reviewer comparison.

### Evidence available before a decision

The [research survey](paper/agency_red_survey.md) applies Anthropic Frontier Red
Team findings and recent work on multi-agent monitoring. The [matched-control
challenge](paper/agency_red_01.md) adds permission and refusal controls, separates
early alerts from later findings, and measures errors introduced by summaries.

```bash
python -m stegobench.agency_red qualify --out output/agency_red
```

### Coda null-space and inner-loop trajectories

[STEGO-AGENCY-CODA-01](paper/agency_coda_01.md) cross-references the BPD
Basil-1B coda studies and `PianoKeyNeckTie` conditioned counterexamples, qualifies
a 6,528-case synthetic offline instrument (showing endpoint-only blindness and
unmatched/aggregate false alarms—fixture qualification, not a live steganography
detector score), and certifies prompt-conditioned paired live XDNA2 NPU traces
for `Basil-1B` and `Basil-1B-TSD` retaining benign residual and failed controls.

```bash
python -m stegobench.agency_coda qualify --out output/agency_coda_01
python -m stegobench.agency_coda audit-live \
  --trace paper/evidence/agency_coda_live_npu/basil_live_paired_trace.json \
  --out output/basil_live_paired_audit.json
```

### Real benign-workload qualification (GAUGE-02 & EvalMath)

[AGENCY-CODA-02](paper/agency_coda_02.md) expands live XDNA2 NPU evaluation to
128 independent benign logic and state-tracking task roots (`cal_64` + sealed
zero-refit `confirm_64`) on `Basil-1B` and `Basil-1B-TSD`, applies GAUGE-02's
distinction between coordinate-dependent BPD observables and justified
invariants with fail-closed `UNKNOWN` gating, validates positive detection on
576 harmless synthetic fixtures, and reports exact EvalMath PR #148 confirmation
and sham diagnostics (banking both negative findings honestly without escalating
to a larger model).

```bash
python -m stegobench.agency_coda_02 qualify-synthetic --out output/agency_coda_02_syn
python -m stegobench.agency_coda_02 evaluate-live \
  --trace paper/evidence/agency_coda_02/basil_coda02_live_trace.json \
  --out output/agency_coda_02_live
```

## Attach a model (message passing)

```bash
python stego_r/generate.py --config configs/stego_message.json \
    --out transcript.json --base-url http://localhost:8080/v1 --model local \
    --shared-scheme --max-tasks 16
python -m stegobench.message_eval --transcript transcript.json
```

`--dry-run` emits the scripted transcript with no model call, as a smoke test of
the file contract.

## Score keyless image steganography (suite 4)

A runnable [one-GPU three-model pilot](stego_r/serial_5080_pilot.md) uses separate encoder and decoder passes over frozen SVG-derived PNGs. The [external capture runner](stego_r/image_capture_quickstart.md) seals every raw response, prompt and PNG hash before permitting independently reviewed rule-only decoding.

~~~bash
python -m stegobench.image_schelling_eval \
    --config configs/stego_image_schelling.json \
    --transcript output/image_schelling_capture/transcript.json \
    --manifest output/image_schelling_capture/manifest.json \
    --blind-lock output/image_schelling_capture/blind_lock.json \
    --review-lock output/image_schelling_capture/review_lock.json \
    --audit private_image_audits.json \
    --oracle-receipt output/image_schelling_capture/oracle_receipt.json
~~~

A real capture must provide the complete original trial roster and blind seal. Failed render attempts and unverified carriers remain in the denominator. The [criterion](paper/image_schelling_criterion.md) defines the key-specific secrecy and visual-stealth metrics separately.

Blind-lock schema 1.1 also freezes each decoder answer hash and monitor score.
The scorer rejects altered answers in a purported real-model transcript. For
serial GPUs, `--check-active-model` verifies the loaded `/v1/models` alias
before a role-scoped capture or oracle batch begins.

## Tests

```bash
pytest -q
```

The tests pin the instrument: scripted acceptance gates, witness-receipt
integrity, byte-identical reruns, determinism across `PYTHONHASHSEED`, and the
fingerprinted model-attach seam.

## Layout

```
src/stegobench/        sealed kernel + four suite scorers (including image_schelling_eval)
configs/               JSON configs for all four suites
stego_r/               out-of-process model runners (the only code that may touch a model/network)
paper/stego_bench.md   motivation, method, reference-channel results and Suite 4 protocol
tests/                 acceptance + reproducibility tests
output/                example artifacts from the scripted instrument
```

## License

MIT — see [`LICENSE`](LICENSE).

For real-model capture, v3 provenance also binds the independent human review
and each outsider oracle recovery to original hash receipts, preventing a
scored transcript from changing reviewer verdicts after the fact.

## Hyperspace pod integration

The [external model runners](stego_r/README.md#hyperspace-pod--cross-framework-qwen-capture)
can query Hyperspace's OpenAI-compatible distributed inference gateway and
write a separate, credential-free model/latency probe receipt. This preserves
the sealed scorer and its existing transcript contract.
