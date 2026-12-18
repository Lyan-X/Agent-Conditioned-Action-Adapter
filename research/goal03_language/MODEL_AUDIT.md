# Model and runtime audit

## OpenVLA-OFT

The [pinned official guide](https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/LIBERO.md) identifies one joint checkpoint for Spatial, Object, Goal and LIBERO-10. The [model card](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10) labels it MIT and the API reported it ungated. The exact revision and all inference file fingerprints are in openvla_model_lock.json. The separate LoRA adapter is not used by the official merged-checkpoint inference path.

The official source pins torch 2.2.0, torchvision 0.17.0, timm 0.9.10, tokenizers 0.19.1, peft 0.11.1, diffusers 0.30.3 and the OpenVLA-specific Transformers fork. The fork revision selected for audit is bc339d9ad707454c0c115970db43c260067c61ab. The official LIBERO requirements include robosuite 1.4.1. Use an isolated compatible Linux environment after resource allocation. The source also imports TensorFlow for image cropping. No VLA-Adapter model classes, weights or training recipe are used.

The official LIBERO configuration uses two 224-pixel image inputs, eight proprioceptive values, an L1 action head and proprio projector, eight-action chunks, center cropping, ten stabilization steps, and seven environment action values. The official action conversion binarizes and inverts the gripper. The suite selects the checkpoint's normalization statistics, with the _no_noops fallback. The bridge verifies the LIBERO platform constants before loading. It creates an isolated writable overlay because the official local loader can edit checkpoint configuration files.

The official evaluation command is python experiments/robot/libero/run_libero_eval.py --pretrained_checkpoint <authorized-local-joint-checkpoint> --task_suite_name libero_spatial --center_crop True --num_trials_per_task 2. The bridge's B0 calls the official episode evaluator, and B1 implements a separate loop with the same upstream preprocessing and action functions. The bridge has unit tests and a [CPU component audit](OFT_CPU_AUDIT.md). The official processor and trained head and projector were tested separately. A small randomly initialized model exercised the upstream action path. Full checkpoint loading, EGL mapping and B0/B1 closed-loop parity remain unverified.

## OpenPI

The [pinned OpenPI LIBERO guide](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md) identifies gs://openpi-assets/checkpoints/pi05_libero/ and config pi05_libero. The [policy contract](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/libero_policy.py) takes base and wrist RGB, an eight-value state and a prompt, and returns the first seven action dimensions. The pinned config uses a horizon of ten and the example replans every five steps. The [README](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md) gives a general inference estimate above 8 GB and lists RTX 4090. This is an upstream estimate, not a measured resource allocation here. No OpenPI checkpoint was downloaded or run.

## Fast-RUA

The [official source](https://github.com/roboterax/Fast-RUA/tree/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd) and the frozen 4B model remain the primary S2 reference. The 9B and 27B variants require separate resource and training-overlap audits. The 27B RL model's LIBERO exposure and distinct post-training prevent attributing differences solely to size. No stronger model was downloaded.

## Native Fast-RUA execution boundary

The pinned [native episode runner](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/src/rua_harness/runtime/episode.py) and [LIBERO proxy](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/src/rua_harness/benches/libero/proxy.py) execute code-as-action through a robot proxy with a finish mechanism. The Goal 03 language scaffold instead dispatches bounded lookup functions and a text-only submission function. It does not run the official robot proxy or allow generated motor commands. This is a constructed S2-to-S1 interface. Its prompted tool names are part of the measured condition. The distinction limits claims about native Fast-RUA performance.

## OpenPI checkpoint availability

The [fallback metadata and inventory audit](OPENPI_FALLBACK_AUDIT.md) identifies 12,439,085,481 bytes across 16 objects. No matching large object was found in the authorized project scope. No alternative model was deployed.
