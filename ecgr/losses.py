"""Training objectives for each fitted readout, with circuits grouped by row."""

import torch

from .readout import PROTOCOLS, grouped_tail, readout_loss


def hide_graph_context(observation, latent, batch_shape, probability, generator):
    """Train on circuit-wide degraded graph evidence while retaining MOS inputs."""
    missing = torch.rand((batch_shape[0], 1), device=latent.device, generator=generator) < probability
    missing = missing.expand(batch_shape).reshape(-1, 1)
    neutral = torch.zeros_like(observation)
    neutral[:, :3] = 0.5
    neutral[:, 5:] = 1 / 3
    return torch.where(missing, neutral, observation), latent.masked_fill(missing, 0.0)


def confidence_step(model, columns, batch, generator):
    structure, slots, observation, latent, evidence, truth = columns
    impaired, masked = hide_graph_context(observation, latent, batch.shape, 0.25, generator)
    target, views = model.target(structure, slots, impaired, masked)
    repaired = torch.stack([model.correct(structure, observation, latent, target.detach(), evidence[:, i], i)
                            for i in range(len(PROTOCOLS))], dim=-1)
    target = target.view(batch.shape)
    truth = truth.view(batch.shape)
    loss = readout_loss(target, views.view(*batch.shape, -1), repaired.view(*batch.shape, -1),
                        evidence.view(*batch.shape, len(PROTOCOLS), -1), truth)
    return loss + 0.12 * grouped_tail((target - truth).abs(), fraction=0.02)


def conductance_loss_step(model, columns, batch, generator):
    structure, slots, observation, latent, evidence, truth = columns
    observed, hidden = hide_graph_context(observation, latent, batch.shape, 0.18, generator)
    target, views = model.target(structure, slots, observed, hidden)
    repaired = torch.stack([model.correct(structure, observation, latent, target.detach(), evidence[:, i], i)
                            for i in range(len(PROTOCOLS))], dim=-1)
    truth, target = truth.view(batch.shape), target.view(batch.shape)
    repaired = repaired.view(*batch.shape, -1)
    evidence = evidence.view(*batch.shape, len(PROTOCOLS), -1)
    loss = readout_loss(target, views.view(*batch.shape, -1), repaired, evidence, truth)
    error = (target - truth).abs()
    transfer_error = (repaired - truth[..., None]).abs()
    harm = (transfer_error - error.detach()[..., None]).clamp_min(0.0) * evidence[..., -1]
    return loss + 0.08 * grouped_tail(error, fraction=0.025) + 0.20 * grouped_tail(harm[..., :2])
