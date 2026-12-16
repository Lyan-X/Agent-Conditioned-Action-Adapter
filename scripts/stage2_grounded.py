"""Minimal grounded action adapter and controlled context readout."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from stage2_spatial import project_pixels, unproject_pixels

CENTER = (0.0, 0.15, 1.0)
SCALE = (0.2, 0.2, 0.15)


class VisualKeypoints(nn.Module):
    """Predict two bowl centers and the plate center from a 64-pixel RGB view."""
    def __init__(self):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.GELU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.GELU())
        self.a, self.b, self.c = block(3, 24), block(24, 48), block(48, 64)
        self.d, self.e = block(112, 48), block(72, 24)
        self.out = nn.Conv2d(24, 2, 1)

    def forward(self, images):
        a = self.a(images.float() / 255.0)
        b = self.b(F.avg_pool2d(a, 2))
        c = self.c(F.avg_pool2d(b, 2))
        d = self.d(torch.cat((F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False), b), 1))
        e = self.e(torch.cat((F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False), a), 1))
        return self.out(e)


def heatmap_loss(logits, points):
    grid_y, grid_x = torch.meshgrid(torch.arange(64, device=logits.device),
                                    torch.arange(64, device=logits.device), indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1).float()
    distance = (grid[None, None] - points[:, :, None, None]).square().sum(-1)
    heat = torch.exp(-distance / (2 * 1.5 ** 2)).flatten(2)
    heat = heat / heat.sum(-1, keepdim=True).clamp_min(1e-8)
    targets = torch.stack(((heat[:, 0] + heat[:, 1]) / 2, heat[:, 2]), dim=1)
    return -(targets * logits.flatten(2).log_softmax(-1)).sum(-1).mean()


def augment(images, points, generator):
    device, n = images.device, len(images)
    # Horizontal reflection and image-space translations preserve keypoint labels.
    flip = torch.rand(n, generator=generator, device=device) < 0.5
    images = torch.where(flip[:, None, None, None], images.flip(-1), images).float()
    points = points.clone()
    points[:, :, 0] = torch.where(flip[:, None], 63 - points[:, :, 0], points[:, :, 0])
    lo = torch.maximum(torch.full((n, 2), -5., device=device), 2 - points.min(dim=1).values)
    hi = torch.minimum(torch.full((n, 2), 5., device=device), 61 - points.max(dim=1).values)
    shift = lo + torch.rand((n, 2), generator=generator, device=device) * (hi - lo).clamp_min(0)
    theta = torch.eye(2, 3, device=device).expand(n, -1, -1).clone()
    theta[:, :, 2] = -2 * shift / 63
    grid = F.affine_grid(theta, images.shape, align_corners=True)
    images = F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=True)
    brightness = 0.9 + 0.2 * torch.rand((n, 1, 1, 1), generator=generator, device=device)
    return (images * brightness).clamp(0, 255), points + shift[:, None]


def keypoints(logits):
    """Decode two separated bowl peaks and one plate peak."""
    output = []
    for heat in logits.detach().cpu():
        bowl = heat[0].clone()
        pts = []
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        for _ in range(2):
            index = int(bowl.argmax())
            y, x = divmod(index, 64)
            pts.append([x, y])
            bowl[(xx - x).square() + (yy - y).square() <= 5 ** 2] = -float("inf")
        index = int(heat[1].argmax())
        y, x = divmod(index, 64)
        output.append([*pts, [x, y]])
    return np.asarray(output, dtype=np.float32)


def select_world(pixels, matrix, far, bowl_z=0.8984, plate_z=0.9025):
    bowls = unproject_pixels(pixels[:2], matrix, bowl_z)
    plate = unproject_pixels(pixels[2:], matrix, plate_z)[0]
    distance = np.linalg.norm(bowls[:, :2] - plate[:2], axis=1)
    index = int(np.argmax(distance) if far else np.argmin(distance))
    return bowls[index].astype(np.float32), plate.astype(np.float32)


class GroundedController(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(11))
        self.register_buffer("std", torch.ones(11))
        self.register_buffer("center", torch.tensor(CENTER))
        self.register_buffer("scale", torch.tensor(SCALE))
        self.net = nn.Sequential(nn.Linear(17, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(),
                                 nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, state, target, plate):
        state = (state - self.mean) / self.std.clamp_min(0.02)
        return self.net(torch.cat((state, (target - self.center) / self.scale,
                                   (plate - self.center) / self.scale), dim=-1))

    def action(self, state, target, plate):
        raw = self(state, target, plate)
        goal = raw[:, :3] * self.scale + self.center
        delta = ((goal - state[:, :3]) / 0.05).clamp(-1, 1)
        return torch.cat((delta, torch.zeros_like(delta), torch.tanh(raw[:, 3:4] / 2)), dim=-1)


class ContextReadout(nn.Module):
    def __init__(self, size=10240):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("std", torch.ones(size))
        self.linear = nn.Linear(size, 1)

    def forward(self, h):
        x = (h - self.mean) / self.std.clamp_min(1e-4) / h.shape[-1] ** 0.5
        return self.linear(x).squeeze(-1)


def pool_context(path, row):
    saved = torch.load(path / (row["key"] + ".pt"), map_location="cpu", weights_only=True)
    end = row["tool_span"][1]
    positions = saved["positions"]
    indices = [i for i, p in enumerate(positions) if p >= max(end, positions[-1] - 11)]
    if not indices:
        raise ValueError("Missing final token span")
    return saved["states"][:, indices, :].float().mean(dim=1).flatten()
