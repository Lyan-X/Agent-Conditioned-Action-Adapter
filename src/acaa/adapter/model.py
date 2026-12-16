"""Cross-attention action adapter over agent states and current-view tokens."""
from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
from torch import Tensor, nn


HiddenStates = Union[Tensor, Sequence[Tensor]]


class ActionAdapter(nn.Module):
    """Predict an H×d_a continuous action chunk.

    Agent states may be [B,S,D], [B,L,S,D], or a sequence of L [B,S,D] tensors.
    Masks use True for padded/ignored positions as in PyTorch attention APIs.
    """

    def __init__(
        self,
        hidden_size: int,
        vision_size: int,
        state_size: int,
        action_dim: int = 7,
        horizon: int = 8,
        width: int = 256,
        heads: int = 8,
        decoder_layers: int = 2,
        max_context_layers: int = 16,
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if min(hidden_size, vision_size, state_size, action_dim, horizon, width, heads, decoder_layers) <= 0:
            raise ValueError("all dimensions and layer counts must be positive")
        self.hidden_size = hidden_size
        self.vision_size = vision_size
        self.state_size = state_size
        self.action_dim = action_dim
        self.horizon = horizon
        self.width = width
        self.max_context_layers = max_context_layers

        self.agent_projection = nn.Linear(hidden_size, width)
        self.layer_embedding = nn.Embedding(max_context_layers, width)
        self.vision_projection = nn.Linear(vision_size, width)
        self.state_projection = nn.Sequential(
            nn.Linear(state_size, width), nn.GELU(), nn.Linear(width, width)
        )
        self.action_queries = nn.Parameter(torch.empty(1, horizon, width))
        nn.init.normal_(self.action_queries, mean=0.0, std=0.02)

        layer = nn.TransformerDecoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            layer, num_layers=decoder_layers, norm=nn.LayerNorm(width)
        )
        self.action_head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, action_dim),
        )

    def _normalize_agent_states(self, states: Optional[HiddenStates]) -> Optional[Tensor]:
        if states is None:
            return None
        if isinstance(states, (tuple, list)):
            if not states:
                raise ValueError("at least one hidden-state layer is required")
            if any(t.ndim != 3 for t in states):
                raise ValueError("each hidden state must have shape [B,S,D]")
            if len({tuple(t.shape) for t in states}) != 1:
                raise ValueError("selected hidden states must share [B,S,D]")
            states = torch.stack(list(states), dim=1)
        elif states.ndim == 3:
            states = states.unsqueeze(1)
        elif states.ndim != 4:
            raise ValueError("agent states must have shape [B,S,D] or [B,L,S,D]")
        if states.shape[-1] != self.hidden_size:
            raise ValueError("agent hidden width does not match hidden_size")
        if states.shape[1] > self.max_context_layers:
            raise ValueError("too many selected layers for layer embeddings")
        return states

    def forward(
        self,
        agent_hidden_states: Optional[HiddenStates],
        current_vision_tokens: Tensor,
        robot_state: Tensor,
        agent_padding_mask: Optional[Tensor] = None,
        vision_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        if current_vision_tokens.ndim != 3:
            raise ValueError("current_vision_tokens must be [B,V,Dv]")
        if robot_state.ndim != 2:
            raise ValueError("robot_state must be [B,Ds]")
        batch = current_vision_tokens.shape[0]
        if robot_state.shape != (batch, self.state_size):
            raise ValueError("robot_state batch/width mismatch")
        if current_vision_tokens.shape[-1] != self.vision_size:
            raise ValueError("vision token width mismatch")

        vision = self.vision_projection(current_vision_tokens)
        if vision_padding_mask is None:
            vision_padding_mask = torch.zeros(
                (batch, vision.shape[1]), dtype=torch.bool, device=vision.device
            )
        if vision_padding_mask.shape != (batch, vision.shape[1]):
            raise ValueError("vision_padding_mask must be [B,V]")

        states = self._normalize_agent_states(agent_hidden_states)
        if states is None:
            agent_memory = vision.new_zeros((batch, 1, self.width))
            agent_padding_mask = torch.ones(
                (batch, 1), dtype=torch.bool, device=vision.device
            )
        else:
            if states.shape[0] != batch:
                raise ValueError("agent state batch mismatch")
            layer_ids = torch.arange(states.shape[1], device=states.device)
            layer_ids = layer_ids.view(1, -1, 1)
            agent_memory = self.agent_projection(states) + self.layer_embedding(layer_ids)
            agent_memory = agent_memory.flatten(1, 2)
            if agent_padding_mask is None:
                agent_padding_mask = torch.zeros(
                    (batch, states.shape[1], states.shape[2]),
                    dtype=torch.bool,
                    device=states.device,
                )
            elif agent_padding_mask.ndim == 2:
                agent_padding_mask = agent_padding_mask.unsqueeze(1).expand(
                    -1, states.shape[1], -1
                )
            if agent_padding_mask.shape != (
                batch, states.shape[1], states.shape[2]
            ):
                raise ValueError("agent mask must be [B,S] or [B,L,S]")
            agent_padding_mask = agent_padding_mask.flatten(1, 2)

        memory = torch.cat((agent_memory, vision), dim=1)
        padding = torch.cat((agent_padding_mask, vision_padding_mask), dim=1)
        state_condition = self.state_projection(robot_state).unsqueeze(1)
        queries = self.action_queries.expand(batch, -1, -1) + state_condition
        action_latents = self.decoder(
            tgt=queries, memory=memory, memory_key_padding_mask=padding
        )
        return self.action_head(action_latents)
