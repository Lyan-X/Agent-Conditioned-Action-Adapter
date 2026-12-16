"""Trainable RGB/proprioception policy and matched context encoders."""
import re
import torch
from torch import nn
from acaa.adapter import ActionAdapter


def tokens(text):
    return re.findall(r"\w+|[^\w\s]", text.lower())


def canonical_text(row):
    # Older captured manifests append the serialized tool call after the result.
    # Restore chronological order without changing the recorded evidence.
    lines = row["text"].splitlines()
    if lines and lines[-1].startswith("assistant tool call: "):
        call = lines.pop()
        index = next((i for i, line in enumerate(lines) if line.startswith("tool: ")), len(lines))
        lines.insert(index, call)
    return "\n".join(lines)


def subgoal_text(row):
    """Render the observed target descriptor as a complete textual subgoal."""
    return "Move the black bowl " + row["structured_descriptor"] + " onto the plate."


SUBGOAL_PROMPT = ("State the next robot action as one concise textual subgoal. "
                  "Include the bowl descriptor and destination. Answer in plain text without calling a tool.")


def generated_tokens(row):
    return tokens(row["generated_subgoal"]) or ["<empty>"]


def vocabulary(records, include_subgoal=False, include_generated=False):
    texts = [canonical_text(row) for row in records]
    if include_subgoal:
        texts.extend(subgoal_text(row) for row in records)
    if include_generated:
        texts.extend(row["generated_subgoal"] or "<empty>" for row in records)
    words = sorted({t for text in texts for t in tokens(text)})
    result = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, w in enumerate(words)}}
    if include_generated:
        result["<empty>"] = len(result)
    return result


def gripper_history(actions):
    """Observable previous command and time since its sign changed."""
    result = []
    previous, age = -1.0, 0
    for action in actions:
        result.append([previous, min(age, 12) / 12.0])
        current = 1.0 if action[6] > 0 else -1.0
        age = age + 1 if current == previous else 1
        previous = current
    return result


class ImageEncoder(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.positions = nn.Parameter(torch.randn(1, 64, width) * 0.02)

    def forward(self, image):
        x = self.network(image.float() / 255.0).flatten(2).transpose(1, 2)
        return x + self.positions


class Policy(nn.Module):
    def __init__(self, arm, vocab_size=0, width=128, hidden_size=2560):
        super().__init__()
        self.arm = arm
        self.config = dict(arm=arm, vocab_size=vocab_size, width=width, hidden_size=hidden_size)
        self.vision = ImageEncoder(width)
        self.register_buffer("state_mean", torch.zeros(11))
        self.register_buffer("state_std", torch.ones(11))
        if arm in ("text", "subgoal", "generated"):
            self.context_embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        elif arm == "structured":
            self.context_embedding = nn.Embedding(2, width)
        elif arm not in ("current", "latent", "latent_last"):
            raise ValueError(arm)
        self.core = ActionAdapter(hidden_size=hidden_size if arm in ("latent", "latent_last") else width,
            vision_size=width, state_size=11, width=width, heads=4, decoder_layers=2,
            max_context_layers=4, horizon=8, action_dim=7)

    def forward(self, image, state, context=None, mask=None):
        vision = self.vision(image)
        state = (state - self.state_mean) / self.state_std.clamp_min(0.02)
        if self.arm in ("text", "subgoal", "generated", "structured"):
            context = self.context_embedding(context.long())
        elif self.arm in ("latent", "latent_last"):
            context = context.float()
        return self.core(context, vision, state, agent_padding_mask=mask)


def context_bank(rows, arm, directory, vocab):
    if arm == "current":
        return None, None
    if arm == "structured":
        values = [0 if r["structured_descriptor"] == "closer to the plate" else 1 for r in rows]
        return torch.tensor(values, dtype=torch.long).unsqueeze(1), None
    if arm in ("text", "subgoal", "generated"):
        render = canonical_text if arm == "text" else subgoal_text
        encoded = [[vocab.get(t, 1) for t in (generated_tokens(r) if arm == "generated"
                    else tokens(render(r)))] for r in rows]
        length = max(map(len, encoded))
        bank = torch.zeros(len(rows), length, dtype=torch.long)
        mask = torch.ones(len(rows), length, dtype=torch.bool)
        for i, ids in enumerate(encoded):
            bank[i, :len(ids)] = torch.tensor(ids)
            mask[i, :len(ids)] = False
        return bank, mask
    if arm not in ("latent", "latent_last"):
        raise ValueError(arm)
    loaded = [torch.load(directory / (r["key"] + ".pt"), map_location="cpu", weights_only=True)["states"]
              for r in rows]
    if arm == "latent_last":
        loaded = [x[-1:] for x in loaded]
    length = max(x.shape[1] for x in loaded)
    bank = torch.zeros(len(rows), loaded[0].shape[0], length, loaded[0].shape[-1], dtype=loaded[0].dtype)
    mask = torch.ones(len(rows), length, dtype=torch.bool)
    for i, x in enumerate(loaded):
        bank[i, :, :x.shape[1]] = x
        mask[i, :x.shape[1]] = False
    return bank, mask


def eligible_records(manifest):
    rows = manifest["records"]
    groups = {}
    for r in rows:
        groups.setdefault((r["initial"], r["family"]), []).append(r)
    return [r for group in groups.values() if len(group) == 2
            and len({r["structured_descriptor"] for r in group}) == 2 for r in group]
