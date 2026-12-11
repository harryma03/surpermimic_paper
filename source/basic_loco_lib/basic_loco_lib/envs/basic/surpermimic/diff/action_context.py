"""Reconstruct the simulator action queue for fitting and imagination."""
import torch


def queued_action(context, action, filter_offset=None, previous_weight=0.0):
    action = action.clamp(-10, 10)
    if filter_offset is None:
        return action
    previous = context[..., filter_offset:filter_offset + action.shape[-1]]
    return (1 - previous_weight) * action + previous_weight * previous


def applied_action(context, action, filter_offset=None, previous_weight=0.0):
    current = queued_action(context, action, filter_offset, previous_weight)
    queue = torch.stack((current, context[..., 3:19], context[..., 19:35]), -2)
    index = context[..., 35].long()[..., None, None].expand(*action.shape[:-1], 1, 16)
    return queue.gather(-2, index).squeeze(-2)


def without_filter_history(context, filter_offset, action_dim):
    if filter_offset is None:
        return context
    return torch.cat((context[..., :filter_offset], context[..., filter_offset + action_dim:]), -1)
