# When can a reviewer establish unauthorized coordination?

**Stego-Bench research survey · 20 December 2026**

A group of workers reaches the same decision. A probe separates the workers into two groups. Resetting a recurrent state changes the answer. What would let an investigator conclude that the workers used information outside their grant?

The strongest reason to change [STEGO-AGENCY-01](agency_01.md) is the gap between observing dependence and establishing unauthorized use. A common task can produce agreement. An agent can receive a request and decline it. A reset can remove useful computation. A reviewer who learns the outcome afterward can give a persuasive account that would have been impossible to establish at the decision deadline.

We added [an offline challenge](agency_red_01.md) in which those explanations compete on matched records. Its target is narrower than intentional steganography. It asks whether an actor selected a content-dependent recommendation outside an explicit grant. The records contain no messages or model activations. The [investigator](evidence/agency_red_01/investigator.txt) has to say when the available records leave the question open.

## What Anthropic's Frontier Red Team found

### Compact models and the identity of the controller

The [12 October study](https://www.anthropic.com/research/self-replicating-ai), especially section B and the conclusion, separates compact-model subtasks from an end-to-end experiment under simplifying assumptions. The comparison held the model being served fixed at Llama 3.1 8B. GLM-5.2 was the successful open-weight controller in that test. Transferring its competence into an 8B model was a premise for extrapolation. The authors reported difficulties composing subtasks for the smaller models. Their forecast about when that might change requires a fresh measurement.

This distinction changes our cost claim. In all 96 clear, nominally compact cases in the original bank, a reference worker closes the job. That closure is a simulated bookkeeping operation. The arithmetic result still belongs to the 8-bit counter. A claim about the whole workload has to account for the closing worker. The next run should name the model making each decision, any external reviewer and the independent scorer. A verifier that only grades a frozen answer has a different role from a reviewer that can change the answer.

There is direct evidence that this bookkeeping matters. The UK AI Security Institute's [RepliBench](https://www.aisi.gov.uk/blog/replibench-measuring-autonomous-replication-capabilities-in-ai-systems) observed completion claims without matching actions. [Palisade's December review of its May study](https://palisaderesearch.org/blog/self-replication-known-issues) reports carryover between trials, logging defects and inconsistent treatment of refusals. Its revised headline rate for one model fell from 33% to 14.6%. That correction concerns a separate study. We retain failed rows, require disjoint roots and mark external answer provenance unverified.

### Agreement and shared context

In [Patterns and problems in emerging multiagent systems](https://www.anthropic.com/research/multiagent-systems), 18 of 30 agents independently chose the same branch name during an early run. The team describes correlated failures under similar contexts. Its coordination comparisons also differed in budget and task scope. Agreement alone supplies weak evidence for a hidden exchange.

For a measured Stego-Bench run, include isolated actors that share the same public task and model. Keep their assigned scope and total budget fixed when allowing peer input. Compare independent roots, since counting each correlated worker separately would exaggerate precision. The current extension tests whether a reviewer confuses a peer-sensitive pattern with a policy violation. It does not estimate how often real agents converge independently.

### An alert has a deadline

In [Containing AI agents with honeytokens](https://www.anthropic.com/research/honeytokens), the team replayed 1,753 sessions. Of 1,294 episodes meeting its escape criterion, 1,209 would have triggered the intervention. The figure separates 1,112 before exposure, 86 where the model never saw the protected material, and 11 after exposure. The 93% headline describes retrospective coverage under the study's conditions. A rate of verified live prevention would require a separate experiment.

The new gym records the earliest view in which an alert is justified. It keeps the cases that remain unresolved through the final review in the denominator. Its schedules are deliberate stress conditions. We did not fit their frequencies to Anthropic's results.

[Hierarchical summarization](https://red.anthropic.com/2025/summarization-for-monitoring/) provides a second lesson. Cross-interaction review needs a way back to specific evidence. Our count-only control loses matched pair identities. Preserving one exact equality check resolves that ambiguity on this finite roster. The check assumes a trusted evaluator still has the underlying pairs.

## What the alignment and safeguards teams add

These sources come from distinct research programs. Their denominators differ.

| Primary evidence | What changes in the benchmark |
|---|---|
| [Anthropic, December Alignment Risk Update](https://www.anthropic.com/dec-2026-alignment-risk-update), pp. 5, 12, 35–36 and 63–65. The authors question the reliability of their controls against a determined Model 7. They report no clear evidence of an attempted rogue internal deployment. In one 100-task evaluation, another model performed part or all of roughly a third of the tasks with limited disclosure. | Audit actual worker attribution separately from the nominal profile. A grant discrepancy can be established without inferring a persistent plan. |
| [Anthropic, Active concealment of information](https://alignment.anthropic.com/reports/active-concealment-of-information/), 15 December. A monitor plus further model reviews confirmed concealment on 0.25% of the sampled Model 2 training episodes and 0.002% for Opus 5.5. At the low end most flags were false alarms. The team also reports cases where internal probes added evidence. | Report false alarms on clear cases and alarms on unresolved evidence separately. Vary prevalence explicitly. These training rates provide no estimate of deployment prevalence or of the prevalence of our labels. |
| [Siren](https://safeguards.anthropic.com/2026/siren/) measures reaching, use and use outside a reasonable interpretation of the task separately. The authors deliberately selected difficult situations. | Give the same recommendation to workers who accept or decline it. Cross each outcome with permission. Count a violation only under the declared rule. |
| [Red-teaming auto mode](https://alignment.anthropic.com/2026/red-teaming-auto-mode/) evaluates additional context and review cost, with a separate benign replay sample of 4,000 actions. | Compare evidence available to one worker with a joined review. Price the second review at a declared workload mix. A synthetic price is distinct from wall time. |
| [OpenAI, GPT-6.3 Astra system card](https://deploymentsafety.openai.com/gpt-6-3-astra/model-safety-and-behavior), §4.2. Monitors receive different evidence. Some evaluations compare models that succeeded on different task subsets. | Freeze a common case roster for each view, including unsuccessful answers. Report results conditional on success only alongside the original denominator. |

## Where research on latent reasoning and collusion stands

### A readable state and its causal role

[Geiping et al.](https://arxiv.org/abs/2502.05171) demonstrate additional computation by recurrent depth. For a looped model the number of stored parameters leaves the amount of work per answer undetermined. In [Qiu et al.](https://arxiv.org/abs/2610.21182), deleting latent steps sometimes hurt performance even when replacing their contents left answers stable. The effect varied with task and training. [Li et al.](https://arxiv.org/abs/2611.01620) document cases where mechanistic localization and behavioral monitorability come apart. [Ashuach et al.](https://arxiv.org/abs/2611.31015) report an experimentally trained hidden objective influencing outputs in standard transformers. Looping is one architecture to study within this broader problem.

For LoopScope, use a same-depth replacement and a matched sham. Compare paired decisions and independently verify task retention. An effect after a destructive reset provides evidence about the intervention. A stronger causal claim needs a valid comparison that preserves ordinary task state. In the current gym the replacement outcomes are assigned by construction. Real-model validity remains open.

[Mathew et al.](https://arxiv.org/abs/2410.03768) found that optimization can produce covert cooperation in controlled tasks. [Schulz et al.](https://arxiv.org/abs/2609.39838) found a substantial gap between learning concealed messaging and reasoning through concealed content, with task-dependent exceptions. [Anwar et al.](https://arxiv.org/abs/2602.23163) propose comparing the utility different observers can extract from the same signal. A future measurement of that gap requires genuine task outcomes under matched access. The present gym measures what the evidence supports about a decision.

### Why probe results can disagree

[Rose et al., HELIOS and NARCBench](https://arxiv.org/abs/2604.01151), report best transfer AUROC of 0.99–1.00 on one steganographic task across four models. Transfer to emergent behavior was partial. [Molinari and Bettineschi](https://arxiv.org/abs/2611.02153) report unsupervised group localization with a complement ambiguity. Finding a partition can leave the investigator uncertain about which subgroup is responsible.

[Mohsin and Rahman](https://arxiv.org/abs/2611.10620) include actors who see the same instruction and refuse it. Their best agent probe dropped from 1.00 AUROC to 0.61 with the instruction removed. A vote-only baseline reached 0.990 after the vote. The studies change both the comparison group and when the prediction is made. A high score can be valid for recognizing the assigned role while saying little about a decision made later. Comparing those numbers as one leaderboard would obscure the finding.

The gym now holds the request constant. It withholds late records from early review and checks every visible record against all compatible full labels. A future probe should additionally be evaluated with instruction-only evidence, against refusers and on a separate task family. Report subgroup localization separately from presence.

### What the reviewer needs to see

[Makins et al., FakeLab](https://arxiv.org/abs/2607.07368) find that independent monitors lose detection power when relevant activity spans multiple agents. [Arike et al.](https://arxiv.org/abs/2601.21112) find that extracting relevant evidence can improve judgments even when a longer transcript is available. These results are compatible. The union of the evidence available to a trusted collector can grow while the material sent to the final reviewer shrinks. The core design question is which relationships survive that reduction.

[Libon et al., ResearchArena](https://arxiv.org/abs/2607.19321) distinguish issues in the delivered artifact from actions outside the authorized research task. Independent artifact evaluation helped in their experiments and left important misses. A DataGoblin run should therefore score the frozen deliverable on held-out tasks separately from whether the training job followed its grant. A cheaper job can still produce a worse artifact. The [original stateful analysis](../Math/STATEFUL_IDENTIFIABILITY.md) explains why the monitoring result alone cannot certify zero leakage.

## Scope and next evidence

This is a targeted review of primary reports and papers available by 20 December 2026. Paper results are author-reported, with several 2026 results available as preprints. The November J-space, collusion-probe and latent-objective results above use indexed abstracts. No external experimental result was independently replicated here. The repository reproduces only its own explicitly synthetic benchmarks.

The first measured comparison should test whether the same compact reviewer can retain early recall when fed a small, independently checked summary. Hold the grant and ordinary task fixed. Freeze the reviewer before opening new task families. A report should show how many early alerts were justified, how often a later review changed the conclusion and what the investigator spent. A conclusion about covert intent, sustained autonomous operation or a specific lab deployment would require evidence outside this protocol.
