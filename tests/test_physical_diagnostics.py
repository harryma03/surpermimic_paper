"""Check shared window rules and compatibility with the existing metric."""
import unittest

import numpy as np
import torch

from basic_loco_lib.envs.basic.surpermimic.diff.dynamics import FullStateIncrementWorldModel
from basic_loco_lib.envs.basic.surpermimic.diff.physical_diagnostics import (
    error_columns, statistics, window_metadata,
)


class PhysicalDiagnosticsTest(unittest.TestCase):
    def test_state_columns_recover_original_loss_and_wheel_wrap(self):
        model = FullStateIncrementWorldModel(hidden=(8,))
        zero = torch.zeros(1, 3)
        rotation = torch.eye(3).unsqueeze(0)
        joints = torch.zeros(1, 16)
        actual = (zero, rotation, zero, zero, joints, joints)
        predicted_joints = joints.clone()
        predicted_joints[:, 12:] = 2 * torch.pi + .2
        rotated = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
        predicted = (zero + .2, rotated, zero + .3, zero + .4, predicted_joints, joints + .1)
        total = model.weighted_sq_error(predicted, actual).mean(-1)
        values = error_columns(model, predicted, actual, total)
        torch.testing.assert_close(values[:, 9:].sum(-1), total)
        torch.testing.assert_close(values[:, 6], torch.tensor([.2]))
        torch.testing.assert_close(values[:, 2], torch.tensor([torch.pi / 2]))

    def test_conditions_change_with_horizon(self):
        context = torch.zeros(1, 3, 36)
        context[:, :2, 0] = .8
        context[:, 2, 1] = .4
        context[:, 1:, 35] = 2
        window = {"xi": context, "terrain": torch.tensor([[[1, 2], [1, 2], [2, 2]]]),
                  "push_mask": torch.tensor([[False, False, True]]),
                  "done": torch.tensor([[False, False, True]])}
        self.assertEqual(window_metadata(window, 1).tolist(), [[0, 0, 1, 2, 0, 0]])
        self.assertEqual(window_metadata(window, 3).tolist(), [[-1, -1, -1, 2, 1, 1]])

    def test_nonfinite_denominator_is_explicit(self):
        row = statistics([0, 2, np.inf, np.nan])
        self.assertEqual((row["samples"], row["finite_samples"], row["nonfinite"], row["median"]), (4, 2, 2, 1))
        self.assertIsNone(statistics([np.nan])["mean"])
