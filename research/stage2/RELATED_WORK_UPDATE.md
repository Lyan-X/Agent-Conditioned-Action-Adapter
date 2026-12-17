# Related work update

Primary sources reviewed on 2026-12-17. The descriptions below summarize the authors' methods. Published claims have not been independently reproduced here.

| Work | Question and architecture | Context and action interface | Grounding and robustness | Evidence and limits | Difference from ACAA |
|---|---|---|---|---|---|
| [ActMem](https://arxiv.org/html/2611.25461) | Memory-conditioned robot manipulation with a VLM and flow action expert | History-derived latent memory reasoning conditions action generation | Perception attention supplies visual features | Memory simulation, real robot and ablations in sections 4 and appendices. Its setting includes its own trained memory mechanism | Direct latent memory conditioning is already close. ACAA must establish a distinct intervention or diagnosis |
| [Unified-RUA](https://arxiv.org/html/2612.16356) | Unify reasoning, tools and continuous trajectories within a robot-use agent | Parallel trajectory queries and a frozen language head | Routing and training-only cross-modal anti-shortcut masking | Simulation and real-world evaluation, including tool and dialogue tasks. The architecture integrates generation | ACAA uses a separate action policy and studies the handoff |
| [Fast-RUA](https://arxiv.org/html/2612.06021) | Locally deployable robot-use agent | Tool invocation and concise reasoning with supervised and reinforcement post-training | 3D perception tools reduce spatial reasoning burden | Simulation and real-world deployment. Tool-call speed measures the agent | Frozen context source in this study. It does not validate the ACAA policy |
| [AgentMem](https://arxiv.org/html/2609.11308) | Recurrent memory agent and steerable action model | Subgoal language and optional image-space targets | Spatial steering and separately varied memory and command interfaces | Four simulation benchmarks and three real-robot task families. Its action model receives current observations and commands | A strong spatially grounded text baseline for ACAA |
| [VLA-Adapter](https://arxiv.org/html/2509.09372) | Efficient action policy using a VLM bridge | Raw features and action queries enter Bridge Attention | Learned feature injection and visual-language conditioning | Simulation and real-world experiments with ablations | Attention-based feature handoff predates this work |
| [When Vision Overrides Language](https://arxiv.org/html/2602.17659) | Diagnose instruction-following failures from visual shortcuts | Counterfactual instruction pairs and dual-branch action guidance | LIBERO-CF tests alternative feasible instructions in the same layout | Simulation and real-world evaluation. Guidance is an inference intervention | Directly overlaps the counterfactual evaluation motivation |
| [CofactVLA](https://arxiv.org/html/2608.04396) | Reduce visual confounding in VLA actions | Language-masked branch, action projection and feature covariance reduction | Counterfactual feature and action interventions | Simulation and real-world experiments. Claims depend on its confounding assumptions | Feature-level nuisance suppression is already studied |
| [What Should a Planner Tell an Action Model?](https://arxiv.org/pdf/2612.23105) | Study content and format of planner context across VLA families | Textual planner context, probes and context replacement | Separates visible information, memory, prediction and format | Six VLA families and three benchmarks. Reports dependence on training distribution | Closest context-content analysis. ACAA adds real tool-return state interventions and spatial diagnostics |

The [Planner study code](https://github.com/choiszt/context-for-vla) and [ActMem project](https://github.com/LigphiDonk/ActMem) are useful follow-up sources. The present review does not support a priority claim for latent handoff, spatial steering or counterfactual robustness in general.

## 2026-12-17 · Additional close work

The following comparison uses the papers or the authors' institutional publication pages. Results are reported by the authors and have not been independently reproduced here.

| Dimension | ProGAL-VLA | In-Context VLA | Breaking Modality Entanglement | Learning What Not to See |
|---|---|---|---|---|
| Primary source | [Paper](https://arxiv.org/abs/2604.09824) and [CVF PDF](https://openaccess.thecvf.com/content/CVPR2026F/papers/Darabi_ProGAL-VLA_Grounded_Alignment_through_Prospective_Reasoning_in_Vision-Language-Action_Models_CVPRF_2026_paper.pdf) | [Paper](https://arxiv.org/html/2608.05738) | [MERL report](https://www.merl.com/publications/TR2026-170) | [Paper](https://arxiv.org/html/2612.24176) |
| Research question | Bind symbolic goals to perceptual entities and detect ambiguity | Make a VLA consume grounded language and tool evidence | Reduce reliance on uninformative sensor correlations | Reduce visual nuisance sensitivity under distribution shift |
| Agent architecture | Slow symbolic planner, grounded state module and fast policy | VLA-Talker with agentic tool use | Multimodal VLA with a training-time regularizer | Existing VLA with training-time augmentation |
| Context source | Instructions, observations and memory | Language and detector, depth and VLM evidence | Camera and other sensor streams | Training scenes and perturbed image regions |
| Representation and interface | 3D entity graph, symbolic goal and cross-attention | Structured grounded context injected into action conditioning | Sensor features and evidence-gated loss | Image recomposition guided by action-loss saliency |
| Grounding | Entity alignment with a contrastive objective | Evidence-conditioned spatial descriptions | Task knowledge identifies informative sensors | Action gradients select regions for replacement |
| Robustness and intervention | Layout and ambiguity tests, alignment ablations | Matched evidence and tool cascade ablations | Sensor perturbation and single-sensor fallback | Counterfactual image edits and invariance supervision |
| Benchmark and limits | LIBERO-Plus and ambiguity benchmark, as reported | RoboCasa-GR1, SimplerEnv, LIBERO and robot tasks, as reported | BEHAVIOR-1K and two robots, as reported | RoboTwin and robot experiments, as reported |
| Difference from ACAA | Strong overlap with visual binding. ACAA measures a separate frozen agent's post-tool hidden states | Strong overlap with agentic tool handoff. ACAA compares hidden-state and text readouts under shared execution | Strong overlap with nuisance invariance. ACAA varies post-tool context while preserving the action target | Strong overlap with counterfactual consistency. ACAA also changes relevant context and measures target binding |

These works further narrow the claim. The binary grounded readout and consistency loss have close precedents. An independent contribution would need evidence from matched agent-context interventions, spatial transfer and execution diagnostics. If simple structured or text interfaces explain the observed gain, the method claim should be withdrawn.

## 2026-12-17 · Latent reasoning and closed-loop attribution

The following primary sources further constrain the contribution. Their results are reported by their authors and were not reproduced here.

| Dimension | Latent Reasoning VLA | TacitVLA | IMPACT-VLA | TRM-VLA |
|---|---|---|---|---|
| Source | [ICML paper](https://proceedings.mlr.press/v306/bai26h.html) | [Paper](https://arxiv.org/html/2610.17540) | [Paper](https://arxiv.org/html/2609.15005) | [CVPR supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Li_TRM-VLA_Temporal-Aware_Chain-of-Thought_CVPR_2026_supplemental.pdf) and [code](https://github.com/Serenos/TRM-VLA) |
| Question | Internalize multimodal reasoning for actions | Separate reasoning supervision from inference-time reasoning latency | Attribute modalities to closed-loop success by behavioral phase | Align temporally aware reasoning and memory with actions |
| Architecture and interface | Unified VLA, continuous latent reasoning conditions actions | Joint backbone and action expert with reasoning tokens masked from current action attention | Existing VLA re-executed after phase-modality replacements | Reasoning and memory modules with a VLA action expert |
| Context and grounding | Text and visual reasoning supervision | Current context and optional asynchronously updated memory ledger | Visual, language and proprioceptive inputs from current environment | Temporal reasoning and stored context |
| Robustness and intervention | Curriculum and latent-action ablations | Matched attention-mask comparison and latency accounting | Closed-loop deletion, insertion and phase interactions | Temporal and memory ablations |
| Evidence and limits | Simulation and robot experiments, as reported | Four benchmarks, as reported, including memory and non-memory tasks | 30 LIBERO tasks with OpenVLA-OFT, as reported | Simulation and physical demonstrations, as reported in the supplement |
| Difference from ACAA | Trains a unified latent reasoning policy | Studies when reasoning text must be generated and attended to | Studies phase-modality influence over closed-loop outcomes | Trains temporal reasoning and memory jointly |
| Remaining ACAA question | Whether a separate frozen agent's executed-tool state adds value over matched text | Whether a real external tool return can be bound to the current scene | How paired post-tool changes propagate through a separate policy | Whether selected post-tool states transfer across fixed layout changes |

IMPACT-VLA is particularly close to the proposed causal evaluation. Our probes and fixed-observation comparisons cannot establish phase-resolved closed-loop attribution. The executed-tool handoff, target-preserving nuisance variants and shared-control oracle ladder provide a narrower comparison.
