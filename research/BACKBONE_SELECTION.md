# Backbone selection and compatibility

## Selected route

Fast-RUA-4B-SFT provides an open robot-use model and a public tool harness. The study uses the [Fast-RUA repository](https://github.com/roboterax/Fast-RUA) at revision ff50c03655fc18ed111396f810a199d93b56a0b9 and the [checkpoint](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) at revision 80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101. The weight file SHA-256 is 9df2b14eab3608b60ad6dbdf07471ec4c2b64304561edd988aeeeb713123aab2. The upstream code and model metadata identify Apache-2.0 terms.

The project uses a custom controlled dispatcher with the model's tool-message format. The initial native sandbox gate is recorded in [G1](runs/G1_20261216_008.json). G4 and G9 execute controlled lookup and inspection tools. The model is prompted to call the tool. Post-return states are extracted with Transformers and a PyTorch attention implementation.

The full parameter hash, fixed-input logits and greedy tool generation were checked around a sidecar optimizer step in [G11](runs/G11_20261216_002_interfaces.json). The tested route remained unchanged.

## Alternatives

A general Qwen3.5 VLM with a project-specific robot harness would expose hidden states and permit custom tools. It would require the project to supply the robot-use behavior. OpenRUA provides a coding-agent robot harness whose external model does not supply the same locally pinned multimodal state contract. These alternatives remain useful for future replication.

## Limits

The model's original tool and language route is retained. The evaluated tool selection is prompted, and the controlled registry supplies the assignment. The agent context stays fixed during each closed-loop rollout.
