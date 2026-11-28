# Collective Multimodal Identity Resolution for Public-Source Intelligence (Intelligent OSINT)

**Technical Machine Learning Report (IEEE Format)** · November 2026  
**Production Deployment:** `https://osint.eryzalabs.cloud` · **Repository:** `alaotach/austint` (`main`)

---

## Abstract

Automated Open-Source Intelligence (OSINT) graph construction faces three coupled challenges: false-positive username matches caused by catch-all HTTP `200` responses, entity ambiguity when linking sparse cross-platform profiles, and confidence collapse along multi-hop traversals under naive multiplicative decay ($c_k = \prod_i \gamma s_i$). We present **Intelligent OSINT (AUSTINT)**, an agentic knowledge-graph constructor with 14 public collectors, deterministic soft-404 probing, tiered per-platform structured extractors, a mandatory consent gate (`Scope.consent_confirmed == True`), swappable identity resolvers, and a redesigned production interface. Evaluating on the `OSINT-Link` benchmark (`1,003` public profiles; `1,533` cleaned pairs across `train=1,017`, `val=196`, `test=226`, and held-out platform `ood_platform_test=94`), a 2-layer typed GraphSAGE+GAT collective network (**CollectiveGNN**, Phase D) achieves **`0.9340` PR-AUC** and **`0.8427` F1** on `test` after pair-forming edge masking and split isolation. Person-clustered paired bootstrap (`1,000` iterations) shows `CollectiveGNN` is **statistically tied** with histogram gradient boosting (`HistGBM`, `0.9174` PR-AUC) and a zero-shot GPT-4.1 LLM judge (`0.9380` PR-AUC) on `test`, while **significantly** improving on username-similarity shortcuts (`+0.1746` PR-AUC) and the standalone Phase C multimodal encoder (`+0.1136` PR-AUC) at `0.6929 ms/pair` end-to-end CPU latency. On the cleaned out-of-platform split (`94` pairs, `14` positives), ranking holds (`0.9018` PR-AUC) while the fixed decision threshold transfers poorly (`0.4333` F1, `0.2826` precision), and the LLM judge leads on F1. We document the leakage audit, an OOD name-copy artifact that eliminated `18` biased positives, shortcut-bias probes, and real-world deployment metrics. A disjoint LinUCB expansion planner (Phase E) is implemented and unit-tested, and remains future work pending live agent transition logs.

**Index Terms** — Collective Entity Resolution, Graph Attention Networks, Contrastive Learning, Temperature Scaling, Open-Source Intelligence, Knowledge Graphs.

---

## I. Introduction

Constructing an accurate target knowledge graph from public sources requires resolving whether each newly discovered web profile, email, repository, or domain belongs to the subject under investigation. Heuristic OSINT scripts suffer from two structural failure modes:
1. **Unverified Expansion:** Catch-all hosts return HTTP `200` templates for arbitrary usernames, polluting graphs with unrelated identities.
2. **Confidence Collapse:** Propagating certainty by chained multiplication, $c_k = \prod_{i=1}^k \gamma s_i$ ($\gamma = 0.85$), pushes `92.04%` of multi-hop in-distribution test scores below `0.1` (PR-AUC `0.4569`, untuned F1 `0.0465`; even after tuning its threshold on `val` to `0.01`, test F1 reaches only `0.4000`, ECE `0.3425`).

We formulate candidate admission as calibrated probabilistic inference followed by collective graph refinement under an unskippable authorization gate. Our key contributions are: (i) the `OSINT-Link` weak-supervision dataset with link masking and person-level splits; (ii) an audited comparison of five resolver families against shortcut baselines using person-clustered paired bootstrap; (iii) discovery and remediation of an OOD Mastodon `rel="me"` name-copy artifact alongside within-split GNN transduction checks; and (iv) a live AWS-deployed analyst dashboard (`https://osint.eryzalabs.cloud`) with tiered structured extractors and Wikipedia-style source citations.

---

## II. Related Work

Collective entity resolution leverages relational dependencies between match decisions rather than scoring pairs independently [1]. GraphSAGE inductive aggregation [2] and Graph Attention Networks (GAT) [3] pass typed messages across evidence edges (`links`, `mentions`, `shared_domain`, `similarity`). Character-level 1D CNNs [4] capture username morphology, while symmetric InfoNCE contrastive pretraining [5], [6] aligns cross-platform embeddings. Scalar temperature scaling [7] and Expected Calibration Error (ECE) [8] measure probability calibration. Textual similarity relies on Sentence-BERT `all-MiniLM-L6-v2` [10], tabular tree baselines use scikit-learn's `HistGradientBoostingClassifier` (inspired by LightGBM [11]), and budgeted tool selection is formulated via disjoint LinUCB [9] (implemented and unit-tested, awaiting live trajectory evaluation).

---

## III. System Architecture & Collection Pipeline

Fourteen collector modules cover identity (`email_intel`, `sherlock`, `maigret`, `github_code_intel`, `playstore_intel`), web/infrastructure (`exa_search`, `crtsh`, `domain_intel`, `web_archive_crawl`, `threat_intel`), and open knowledge/geospatial (`open_data_intel`, `nominatim`, `wikidata`), with `breach_intel` disabled by default via `OSINT_ENABLE_BREACH_INTEL`. Every host is probed with a synthetic nonexistent handle (`zzqwx991827364nonexistent`) and guarded by `35` curated catch-all blocks plus `64 KB` soft-404 inspection.

![End-to-End Intelligent OSINT Architecture and ML Pipeline](./figures/pipeline_architecture.png)

---

## IV. Mathematical Formulations & Algorithms

### A. Contextual Feature Vector (`TargetContext`)
Given incremental `TargetContext` $\mathcal{C} = (\mathcal{N}, \mathcal{U}, \mathcal{L}, \mathcal{D}, \mathcal{T})$ and hit $h$, [features.py](../osint_agent/ml/features.py) computes $\mathbf{x}_{\text{hand}} \in [0, 1]^9$ (with self-declared pair-forming links masked before overlap calculation):
$$\mathbf{x}_{\text{hand}}(h, \mathcal{C}) = \big[s_{\text{name}},\, s_{\text{uname}},\, s_{\text{text}},\, \mathbb{I}_{\text{loc}},\, \mathbb{I}_{\text{dom}},\, \ell_{\text{uname}},\, s_{\text{tok}},\, \mathbb{I}_{\text{text}},\, \mathbb{I}_{\text{exact}}\big]^\top$$

### B. Monotonic Constrained Logistic Regression (`LearnedResolver`)
Parameters $(\mathbf{w}, b)$ are fit via L-BFGS-B in [resolver.py](../osint_agent/ml/resolver.py) under strict non-negativity box constraints $\mathbf{w} \ge \mathbf{0}$ and balanced class weights $\omega_i$:
$$\min_{\mathbf{w} \ge \mathbf{0},\, b \in \mathbb{R}} \; \frac{1}{\sum_i \omega_i} \sum_{i=1}^N \omega_i \, \ell_{\text{BCE}}\!\left(\sigma(\mathbf{w}^\top \mathbf{x}_i + b), y_i\right) + \frac{1}{2N}\|\mathbf{w}\|_2^2$$

### C. Multimodal Dual-Encoder Network (`MultimodalIdentityNet`, Phase C)
In [neural.py](../osint_agent/ml/neural.py), each profile $p$ is mapped to $\mathbf{e}_p \in \mathbb{R}^{64}$ (`||e_p||_2 = 1`) fusing: (1) a 3-branch 1D CharCNN ($k \in \{2, 3, 4\}$, 32 filters each + max-pool), (2) a Bio (`64-D`) + 16-bin MD5 location-hash MLP, and (3) a CLIP avatar MLP (`64-D`) + scalar pHash similarity $s_{\text{pHash}}$. Stage 1 pretrains positive pairs $(a_i, b_i)_{i=1}^B$ with symmetric InfoNCE ($\tau = 0.1$):
$$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{2B}\sum_{i=1}^B \left[\log \frac{\exp(\mathbf{e}_{a_i}^\top \mathbf{e}_{b_i} / \tau)}{\sum_{j=1}^B \exp(\mathbf{e}_{a_i}^\top \mathbf{e}_{b_j} / \tau)} + \log \frac{\exp(\mathbf{e}_{a_i}^\top \mathbf{e}_{b_i} / \tau)}{\sum_{j=1}^B \exp(\mathbf{e}_{a_j}^\top \mathbf{e}_{b_i} / \tau)}\right]$$
Stage 2 trains a `146 -> 64 -> 32 -> 1` pair MLP on $\mathbf{z}_{ab} = [|\mathbf{e}_a - \mathbf{e}_b|;\, \mathbf{e}_a \odot \mathbf{e}_b;\, \mathbf{f}_{\text{link}};\, \mathbf{x}_{\text{hand}};\, s_{\text{pHash}}]$ with weighted BCE, followed by validation L-BFGS temperature scaling ($T = 1.449$).

### D. Collective Identity Resolution (`CollectiveGNN`, Phase D)
In [gnn.py](../osint_agent/ml/gnn.py), each split forms an isolated directed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{R})$ (`12-D` node features, `hidden_dim=32`) with four edge types $\mathcal{R} = \{\text{links}, \text{mentions}, \text{shared\_domain}, \text{similarity}\}$ ($\text{Jaccard}_2 \ge 0.65$, excluding `19` generic domains). Two `GraphSAGEGATLayer`s compute typed attention weights and predict a **residual logit correction** over Phase C logits (validation $T_{\text{GNN}} = 2.216$, reducing val ECE `0.0351 -> 0.0280`):
$$\alpha_{u \to v, r} = \operatorname{softmax}_u\!\left(\operatorname{LeakyReLU}_{0.2}\!\left(\mathbf{a}^\top [W_{\text{self}}\mathbf{h}_v;\, W_{\text{neigh}}\mathbf{h}_u;\, \mathbf{e}_r]\right)\right), \qquad \hat{p}_v^{\text{GNN}} = \sigma\!\left(\frac{\operatorname{logit}(p_v^{(C)}) + \Delta_\theta([\mathbf{h}_v^{(0)};\, \mathbf{h}_v^{(2)}])}{T_{\text{GNN}}}\right)$$
Within a split, candidates sharing an anchor entity message each other, making `CollectiveGNN` **transductive within one investigation graph** (matching live agent deployment) with zero cross-split leakage.

### E. Contextual Bandit Policy (`LinUCB`, Phase E — Implemented, Future Work)
In [bandit.py](../osint_agent/ml/bandit.py), disjoint ridge estimators ($A_a \leftarrow A_a + \mathbf{s}\mathbf{s}^\top$, $\mathbf{b}_a \leftarrow \mathbf{b}_a + \frac{r}{c_a}\mathbf{s}$, $\alpha=0.5$) score collector arms over a `16-D` frontier state. Unit tests pass; evaluation currently reports `skipped_no_agent_transitions` pending logged `policy_transitions.jsonl` trajectories.

```text
Algorithm 1: Contrastive Multimodal Training & Collective GNN Refinement
Input: D_train, D_val, E_c=8, E_cls=15, E_gnn=60
1. Pretrain CharCNN + Bio/Loc + CLIP encoders on positive pairs via symmetric InfoNCE (tau=0.1).
2. Train pair MLP on [|e_a - e_b|, e_a * e_b, f_link, x_hand, s_pHash] with weighted BCE; fit T_C.
3. Build isolated per-split graph G_split (pair-forming links masked); init node feats from p_C.
4. Train 2-layer typed GraphSAGE+GAT to predict residual delta logits z_GNN = logit(p_C) + Delta.
5. Fit T_GNN on D_val; apply p_GNN = sigmoid(z_GNN / T_GNN) at graph refinement time.
```

---

## V. Dataset & Cleaning Audit (`OSINT-Link`)

Using `1,003` crawled public profiles (no raw bios/photos persisted), splits are person-disjoint across `train` / `val` / `test` (`person_leakage_verified = True`). On OOD auditing, we removed `26` duplicate rows, `2` rows shared with `test`, and `18` Mastodon `rel="me"` positives where `display_name` had been copied verbatim onto `personal_site` (`100%` exact-name shortcut). The cleaned OOD split holds out platforms (`devto`, `mastodon`) rather than people (`61` unique persons). An automated check flagged `0/100` zero-signal positives; full manual noise labeling remains future work.

| Split | Total Pairs | Positives | Negatives | Pos Rate | Unique Persons |
|---|---:|---:|---:|---:|---:|
| `train` | 1,017 | 363 | 654 | 0.3569 | 273 |
| `val` | 196 | 70 | 126 | 0.3571 | 58 |
| `test` | 226 | 83 | 143 | 0.3673 | 60 |
| `ood_platform_test` (cleaned) | 94 | 14 | 80 | 0.1489 | 61 |

---

## VI. Quantitative Results, Ablations & Audits

### A. In-Distribution Test Split (`n = 226`, `83` positives)
| Model | Precision | Recall | F1 | PR-AUC | ECE | Latency (ms/pair) |
|---|---:|---:|---:|---:|---:|---:|
| Chain Heuristic (untuned) | -- | -- | 0.0465 | 0.4569 | 0.3425 | -- |
| Chain Heuristic (val `t=0.01`) | 0.4306 | 0.3735 | 0.4000 | 0.4569 | 0.3425 | -- |
| `rule_baseline` (`t=0.4`) | 0.8431 | 0.5181 | 0.6418 | 0.7414 | 0.1369 | 0.0021 |
| `logistic_regression` (`w>=0`) | 0.8955 | 0.7229 | 0.8000 | 0.8685 | 0.1323 | **0.0008** |
| `hist_gradient_boosting` | **0.9531** | 0.7349 | 0.8299 | 0.9174 | **0.0549** | 0.0048 |
| `phase_c_neural` (CharCNN+CLIP) | 0.6951 | 0.6867 | 0.6909 | 0.8216 | 0.0875 | 0.1609 |
| **`phase_c_plus_gnn` (Audited)** | 0.7895 | **0.9036** | **0.8427** | **0.9340** | 0.0707 | 0.6929 (e2e) / 0.0056 (gnn) |
| LLM Judge `minimal`\* (`t=0.18`) | -- | -- | 0.8344 | 0.9249 | 0.1135 (0.0806 iso) | n/a (`61,468` tok, `~$0.14`) |
| LLM Judge `field_by_field`\* (`t=0.17`) | -- | -- | **0.8642** | **0.9380** | 0.1292 (0.0644 iso) | n/a (`72,889` tok, `~$0.17`) |
| `username_sim_only` (shortcut) | 1.0000 | 0.6024 | 0.7519 | 0.7621 | 0.2172 | -- |
| `platform_pair_only` (shortcut) | 0.5940 | 0.9518 | 0.7315 | 0.6156 | 0.0516 | -- |

\*Reported as `gpt-4.1` via an unofficial route (`g4f/GithubCopilot`); dollar cost estimated from token counts at `$2.00/1M` input, `$8.00/1M` output. `raw_no_sim` (`326,305` tok, `~$0.75`) is excluded from comparison because raw bios were absent and part of the split used EryzaLabs.

### B. Cleaned Out-of-Platform OOD Split (`n = 94`, `14` positives, `devto`/`mastodon` held out)
| Model | Precision | Recall | F1 | PR-AUC | ECE | Latency (ms/pair) |
|---|---:|---:|---:|---:|---:|---:|
| Chain Heuristic (val `t=0.01`) | 0.1724 | 0.3571 | 0.2326 | 0.2448 | 0.1538 | -- |
| `rule_baseline` (`t=0.4`) | 0.8182 | 0.6429 | 0.7200 | 0.8414 | 0.1828 | 0.0014 |
| `logistic_regression` (`w>=0`) | 0.8571 | 0.8571 | 0.8571 | 0.8872 | 0.1742 | 0.0020 |
| `hist_gradient_boosting` | **0.9231** | 0.8571 | **0.8889** | 0.8605 | **0.0442** | 0.0115 |
| `phase_c_neural` (cleaned OOD) | 0.4815 | **0.9286** | 0.6341 | 0.8586 | 0.2508 | 0.0826 |
| `phase_c_plus_gnn` (Audited) | 0.2826 | **0.9286** | 0.4333 | **0.9018** | 0.3250 | -- |
| LLM Judge `minimal`\* | -- | -- | 0.8966 | 0.9911 | 0.0670 (0.0363 iso) | n/a\* |
| LLM Judge `field_by_field`\* | -- | -- | **0.9655** | **0.9952** | 0.0712 (0.0292 iso) | n/a\* |
| `username_sim_only` (shortcut) | 0.8462 | 0.7857 | 0.8148 | 0.8323 | 0.1789 | -- |
| `exact_display_name_only` | 1.0000 | 0.5000 | 0.6667 | 0.5745 | 0.2172 | -- |

### C. Person-Clustered Paired Bootstrap (`1,000` iterations, seed `42`)
| Split | Comparison | $\Delta\text{PR-AUC}$ [95% CI] | PR-AUC Sig. | $\Delta\text{F1}$ [95% CI] | F1 Sig. |
|---|---|---:|---|---:|---|
| `test` | GNN vs `username_sim_only` | `+0.1746 [+0.1059, +0.2477]` | **significant** | `+0.0949 [+0.0145, +0.1798]` | **significant** |
| `test` | GNN vs Neural (Phase C) | `+0.1136 [+0.0726, +0.1581]` | **significant** | `+0.1534 [+0.0915, +0.2233]` | **significant** |
| `test` | Neural vs HistGBM | `-0.0948 [-0.1541, -0.0429]` | **significant** | `-0.1373 [-0.2089, -0.0699]` | **significant** |
| `test` | GNN vs HistGBM | `+0.0188 [-0.0226, +0.0636]` | not significant | `+0.0161 [-0.0609, +0.0912]` | not significant |
| `test` | GNN vs LLM `minimal` | `+0.0108 [-0.0367, +0.0611]` | not significant | `+0.0109 [-0.0742, +0.0921]` | not significant |
| `test` | GNN vs LLM `field_by_field` | `-0.0021 [-0.0430, +0.0432]` | not significant | `-0.0198 [-0.0898, +0.0559]` | not significant |
| `ood` | GNN vs HistGBM | `+0.0362 [-0.0434, +0.1161]` | not significant | `-0.4499 [-0.6300, -0.2701]` | **significant** |
| `ood` | GNN vs LLM `field_by_field` | `-0.0949 [-0.2473, +0.0000]` | not significant | `-0.5281 [-0.7028, -0.3422]` | **significant** |

![Precision-Recall Operating Points on OOD Split](./figures/pr_curves.png)

![Calibration Reliability Diagram for Phase C Neural and Phase D Collective GNN](./figures/reliability_diagram.png)

### D. Leakage Audits, Negative-Type False-Positive Rates & Ablations
- **GNN Edge Audit:** Masking pair-forming links and isolating splits preserves test accuracy (`0.9250` pre-audit -> `0.9340` audited PR-AUC). Removing shared-anchor edges (`candidate_only_edges`) drops test PR-AUC to `0.8532` (F1 `0.7123`) and OOD PR-AUC to `0.7897` (F1 `0.6316`), showing that transductive within-investigation context supplies substantial signal.
- **False-Positive Rate by Negative Type (`test`, `n=143` negatives):** Comparing Phase C Neural vs. `CollectiveGNN` (`t=0.5`): `diff_person_fallback` (`n=36`) `0.167 -> 0.139`; `same_display_name_diff_links` (`n=10`) `0.500 -> 0.300`; `same_name_diff_org_city` (`n=45`) `0.089 -> 0.089`; `similar_username_diff_person` (`n=52`) `0.192 -> 0.154`.
- **Phase C Ablations (computed on pre-cleaning 140-row OOD split):** On `test`, removing bio/location (`0.8849` PR-AUC) or contrastive pretraining (`0.8997` PR-AUC) actually outperformed `full_model` (`0.8216`), whereas removing photo CLIP/pHash or hard negatives hurt old-OOD F1 (`0.7257 -> 0.5217` and `0.6067`).

---

## VII. Production System & Case Study (`Jyoti Singh Kirar`, `https://osint.eryzalabs.cloud`)

Deployed behind Nginx + Certbot TLS on AWS EC2 (`systemd` on `127.0.0.1:2436`). On ground-truth self-check (`alaotach`, `20` open URLs), the agent achieved **`50.0%` open-profile recall** (`10/20` matched, `53` profile nodes discovered) plus `1/3` login-walled profiles (`LinkedIn`). Tiered extractors increased real profile fields across GitHub (`8 -> 12`), SoundCloud (`2 -> 7`), YouTube API (`2 -> 9`), Chess.com (`6 -> 8`), and Wattpad (`5 -> 7`).

Figures below show the redesigned UI (`Compact` default cards, centered `780px` Inspector modal, Wikipedia-style citations) on the consented investigation of **Jyoti Singh Kirar** (written consent confirmed on file; `14` nodes, `31` edges, `25` audit events):

![Launch Investigation](./figures/jyoti_launch.png)
![Live Scan Telemetry](./figures/jyoti_scan.png)
![Subject Identity Dossier (Jyoti Singh Kirar)](./figures/jyoti_results.png)
![Compact Cards Below Sticky Filter Bar](./figures/jyoti_cards.png)
![Centered Inspector Dialog Modal](./figures/jyoti_inspector.png)
![Cytoscape Knowledge Graph](./figures/jyoti_graph.png)
![Year-Grouped Timeline](./figures/jyoti_timeline.png)
![Grouped Audit Log](./figures/jyoti_audit.png)
![Executive Report](./figures/jyoti_report.png)

---

## VIII. Ethics, Governance & Threats to Validity

Every run enforces `consent_confirmed=True` and logs to `audit.jsonl`; breach lookups stay off by default and sensitive fields are masked behind explicit reveal controls. Public access to `https://osint.eryzalabs.cloud` should be protected via HTTP Basic Auth / IP allowlist prior to open sharing. Validity threats: (1) small sample (`1,533` pairs; `14` cleaned OOD positives); (2) GitHub/Fediverse developer skew; (3) OOD threshold mismatch (`0.4333` F1 despite `0.9018` PR-AUC — we hypothesize per-platform recalibration fixes this); (4) transductive GNN dependence on the candidate graph; (5) unofficial LLM routes (`g4f`/EryzaLabs) and non-comparable `raw_no_sim`; and (6) unevaluated Phase E LinUCB planner.

---

## IX. Conclusion & Future Work

`CollectiveGNN` matches `HistGBM` and a GPT-4.1 judge in-distribution (`0.9340` PR-AUC, statistically tied) at `0.6929 ms/pair` CPU latency while significantly beating username-similarity shortcuts (`+0.1746` PR-AUC) and standalone neural encoders (`+0.1136` PR-AUC). Future work: collect live `policy_transitions.jsonl` logs to evaluate Phase E LinUCB against Rule/LLM planners, recalibrate per-platform OOD thresholds, and complete a full manual label-noise audit.

---

## References

[1] I. Bhattacharya and L. Getoor, "Collective entity resolution in relational data," *ACM TKDD*, vol. 1, no. 1, 2007.  
[2] W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive representation learning on large graphs," *NeurIPS*, 2017.  
[3] P. Veličković et al., "Graph attention networks," *ICLR*, 2018.  
[4] X. Zhang, J. Zhao, and Y. LeCun, "Character-level convolutional networks for text classification," *NeurIPS*, 2015.  
[5] A. van den Oord, Y. Li, and O. Vinyals, "Representation learning with contrastive predictive coding," *arXiv:1807.03748*, 2018.  
[6] A. Radford et al., "Learning transferable visual models from natural language supervision," *ICML*, 2021.  
[7] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," *ICML*, 2017.  
[8] M. P. Naeini, G. F. Cooper, and M. Hauskrecht, "Obtaining well calibrated probabilities using Bayesian binning," *AAAI*, 2015.  
[9] L. Li, W. Chu, J. Langford, and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," *WWW*, 2010.  
[10] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," *EMNLP-IJCNLP*, 2019.  
[11] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," *NeurIPS*, 2017 (basis for scikit-learn `HistGradientBoostingClassifier`).
