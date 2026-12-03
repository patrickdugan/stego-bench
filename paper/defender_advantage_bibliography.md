# Defender advantage: research bibliography (2026-12-03)

This bibliography accompanies [the SADBench defense integration](sadbench_defender_protocol.md).
Primary publication links rather than redistributed PDFs are used because redistribution
permissions differ. Findings are authors' results, not StegoBench reproductions.

| Publication | Relevance to defensive research |
|---|---|
| [Sun et al., Stego Battlefield: Evaluating Image Steganography Attacks and Steganalysis Defenses (2026)](https://arxiv.org/abs/2605.05789) | SADBench compares image-cover detection, transfer, and efficiency; reported strong in-domain detection and poor detector transfer. |
| [Motwani et al., Secret Collusion among AI Agents (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/861f7dad098aec1c3560fb7add468d41-Abstract-Conference.html) | Threat model and limits of output oversight. |
| [Mathew et al., Hidden in Plain Text (IJCNLP-AACL 2025)](https://aclanthology.org/2025.ijcnlp-long.34/) | Emergent collusion and incomplete monitoring/paraphrase mitigation. |
| [Zolkowski et al., Early Signs of Steganographic Capabilities in Frontier LLMs (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3eb660055cdcdc9a545a0b16c1eff80d-Abstract-Conference.html) | Monitor performance depends on agent affordances. |
| [Westphal et al., Now You (Still) See Me (2026)](https://arxiv.org/abs/2606.09411) | Activation probes can fail under distribution shift; changed evaluation contexts can recover detectability. |
| [Lange et al., Language Models can Learn High-Capacity Secure Steganography (ICML workshop 2026)](https://iarcuschin.com/publication/mec-llm/) | Reported output-feature AUC 0.62 and full-logit AUC 1.00 for a particular model organism; compare visibility arms. |
| [Rippin et al., Tool Use Enables Undetectable Steganography in Multi-Agent LLM Systems (2026)](https://arxiv.org/abs/2606.28425) | Agent tool access changes the oversight threat model. |
| [Pang et al., Codetta (2026)](https://arxiv.org/abs/2609.28900) | Limits of transcript-only auditing for independent agents. |
| [Schroeder de Witt et al., Perfectly Secure Steganography Using Minimum Entropy Coupling (ICLR 2023)](https://arxiv.org/abs/2210.14889) | Information-theoretic ceiling for passive observation. |
| [Yan et al., A Comprehensive Survey on Linguistic Steganography (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.1058/) | Countermeasure and evaluation taxonomy. |

## Research questions

* Does detector recall at a prespecified false-positive rate improve with model capacity or recurrent depth on sealed, independently sourced data?
* How large is the in-domain to held-out-domain drop at a threshold fixed before testing?
* Does authorized runtime instrumentation improve detection beyond content-only monitoring?
* What detection cost and legitimate task utility accompany the improvement?

For balanced class priors, the optimal classifier's accuracy for observations drawn
from P0 and P1 is (1 + TV(P0,P1))/2. An advantage is conditional on
observable evidence; it does not establish universal detectability.

No conference photographs, case identifiers, restricted findings, harmful payloads,
or concealment implementation are part of this research track.
