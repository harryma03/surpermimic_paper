"""Keep simulator event ordering independent of the learned transition."""
import torch


def transition_successors(observed, terminal, before_push, done, pushed, event_mode):
    observed = torch.where(done[:, None], terminal, observed)
    push_mask = pushed & ~done
    physical = torch.where(push_mask[:, None], before_push, observed)
    # Preserve the historical exclusion of a reset row with a scheduled kick.
    if event_mode == "factorized":
        return physical, observed, physical, push_mask, ~pushed
    return physical, observed, observed, push_mask, torch.ones_like(done)
