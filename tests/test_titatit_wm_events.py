"""Event ordering, action-delay derivatives and four factorization combinations."""
import itertools
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from basic_loco_lib.algo.surpermimic.geometry import flatten_state
from basic_loco_lib.algo.surpermimic.learner import MimicWmLearner
from basic_loco_lib.envs.basic.surpermimic.agent_cfg import VelocityWmConfig
from basic_loco_lib.envs.basic.surpermimic.agents.learner import VelocityWmLearner
from basic_loco_lib.envs.basic.surpermimic.diff.action_context import applied_action
from basic_loco_lib.envs.basic.surpermimic.diff.dynamics import FullStateIncrementWorldModel
from basic_loco_lib.envs.basic.surpermimic.diff.events import transition_successors
from basic_loco_lib.envs.basic.surpermimic.diff.matched_evaluation import score_windows
from basic_loco_lib.envs.basic.surpermimic.diff.ppo_context import apply_push
from basic_loco_lib.envs.basic.surpermimic.lifecycle import D5wWmTaskLifecycle


def state(batch):
    return (torch.zeros(batch, 3), torch.eye(3).expand(batch, -1, -1),
            torch.ones(batch, 3), torch.zeros(batch, 3),
            torch.zeros(batch, 16), torch.zeros(batch, 16))


class EventFactorizationTest(unittest.TestCase):
    def test_terminal_and_timeout_rows_win_over_post_reset_push(self):
        observed = torch.full((4, 2), 20.)
        terminal = torch.full_like(observed, 9.)
        before = torch.full_like(observed, 12.)
        done = torch.tensor([False, False, True, True])
        pushed = torch.tensor([False, True, False, True])
        for mode in ("factorized", "monolithic"):
            physical, actual, target, event, valid = transition_successors(
                observed, terminal, before, done, pushed, mode)
            torch.testing.assert_close(physical[:, 0], torch.tensor([20., 12., 9., 9.]))
            torch.testing.assert_close(actual[:, 0], torch.tensor([20., 20., 9., 9.]))
            torch.testing.assert_close(event, torch.tensor([False, True, False, False]))
            torch.testing.assert_close(target, physical if mode == "factorized" else actual)
            torch.testing.assert_close(valid, ~pushed if mode == "factorized" else torch.ones_like(done))

    def test_action_delay_jacobian_and_future_gradient(self):
        current = torch.randn(3, 16, requires_grad=True)
        context = torch.zeros(3, 88)
        context[:, 35] = torch.arange(3)
        immediate, = torch.autograd.grad(applied_action(context, current).sum(), current)
        torch.testing.assert_close(immediate[:, 0], torch.tensor([1., 0., 0.]))
        next_context = torch.cat((context[:, :3], current, context[:, 3:19], context[:, 35:]), -1)
        future, = torch.autograd.grad(applied_action(next_context, torch.zeros_like(current)).sum(), current)
        torch.testing.assert_close(future[:, 0], torch.tensor([0., 1., 0.]))

    def test_velocity_override_jacobian(self):
        s = state(2)
        s[2].requires_grad_()
        c = torch.zeros(2, 92)
        c[0, 91] = 1
        next_state = apply_push(s, c, .02, {"push_x": (-1, 1), "push_y": (-1, 1)}, torch.zeros(2, 2))
        derivative, = torch.autograd.grad(next_state[2].sum(), s[2])
        torch.testing.assert_close(derivative, torch.tensor([[1., 1., 1.], [0., 0., 1.]]))
        for index in (0, 1, 3, 4, 5):
            self.assertIs(next_state[index], s[index])

    def test_four_groups_shared_imagination_and_actor_gradient(self):
        s = state(2)
        context = torch.zeros(2, 92)
        context[0, 91] = 1.
        obs = torch.ones(2, 1, 16)
        randomness = torch.zeros(2, 44)
        torch.manual_seed(12)
        signatures = []
        for input_mode, event_mode in itertools.product(("physical", "legacy"), ("factorized", "monolithic")):
            with self.subTest(input=input_mode, event=event_mode):
                learner = VelocityWmLearner.__new__(VelocityWmLearner)
                learner.cfg = VelocityWmConfig(wm_input_mode=input_mode, wm_event_mode=event_mode)
                alignment = {"num_bodies": 1, "base_index": 0, "push_x": (-1., 1.), "push_y": (-1., 1.)}
                learner.mdp = SimpleNamespace(
                    ppo_alignment=alignment, dt=.02, actor_dims=(16,),
                    pack_history=lambda history, dims: history.flatten(1),
                    normalize_context=lambda c: c, next_context=lambda c, *args: c,
                    obs=lambda s, action, *args: action, add_noise=lambda o, *args: o,
                )
                learner.pi = nn.Linear(16, 16)
                learner.pi.forward = lambda x, force_fp32=False: nn.functional.linear(
                    x, learner.pi.weight, learner.pi.bias)
                learner.wm = FullStateIncrementWorldModel(
                    hidden=(16,), context_dim=92, ppo_alignment=alignment, input_mode=input_mode)
                with torch.no_grad():
                    learner.wm.net[-1].weight.normal_(std=.1)
                inputs = (s, obs, torch.zeros(2), context, randomness)
                eager = learner._imag_step(*inputs)
                compiled = torch.compile(learner._imag_step, backend="aot_eager", fullgraph=True)(*inputs)
                for actual, expected in zip(compiled[0], eager[0]):
                    torch.testing.assert_close(actual, expected)
                predicted, _, _, _, _, physical = eager
                torch.testing.assert_close(predicted[2][0], physical[2][0])
                if event_mode == "factorized":
                    torch.testing.assert_close(predicted[2][1, :2], torch.full((2,), -1.))
                else:
                    torch.testing.assert_close(predicted[2], physical[2])
                loss = learner.wm.weighted_sq_error(physical, s).mean()
                self.assertTrue(loss.isfinite())
                loss.backward()
                self.assertGreater(float(learner.pi.weight.grad.norm()), 0.)
                signatures.append(tuple(x.shape for x in predicted))
        self.assertTrue(all(shape == signatures[0] for shape in signatures))

    def test_matched_scoring_keeps_terminal_pre_reset_and_is_not_oracle(self):
        initial = state(2)
        observed = list(initial)
        observed[2] = initial[2].clone()
        observed[2][1, :2] = 5.
        context = torch.zeros(2, 1, 92)
        model = SimpleNamespace(
            step=lambda s, a, c: s,
            weighted_sq_error=lambda a, b: (a[2]-b[2]).square(),
            predict_contact_forces=False,
        )
        mdp = SimpleNamespace(
            terrain_offset=92, dt=.02, rough_terrain=False, max_step_reward=1.,
            ppo_alignment={"push_x": (-1., 1.), "push_y": (-1., 1.)},
            normalize_context=lambda c: c, reward=lambda *args, **kwargs: torch.zeros(2),
        )
        window = dict(s=flatten_state(initial)[:, None], s1_observed=flatten_state(observed)[:, None],
                      xi=context, a=torch.zeros(2, 1, 16), a_prev=torch.zeros(2, 1, 16),
                      r=torch.zeros(2, 1), done=torch.tensor([[True], [False]]),
                      push_mask=torch.tensor([[False], [True]]))
        scores = score_windows(model, mdp, window, event_mode="factorized", push_enabled=True, seed=7)
        self.assertEqual(scores["1"]["no_push_window"]["samples"], 1)
        self.assertEqual(scores["1"]["no_push_window"]["state_error"], 0.)
        self.assertEqual(scores["1"]["push_window"]["samples"], 1)
        self.assertGreater(scores["1"]["push_window"]["state_error"], 0.)

    def test_normalizers_exclude_holdout_and_skip_empty_valid_batch(self):
        learner = MimicWmLearner.__new__(MimicWmLearner)
        learner.cfg = VelocityWmConfig(wm_norm_samples="valid")
        learner._normalization_mask = lambda: torch.tensor([True, False, True])
        learner.mdp = SimpleNamespace(normalize_context=lambda context: context)
        learner.wm = FullStateIncrementWorldModel(hidden=(16,))
        flat = flatten_state(state(3))
        context = torch.zeros(3, 88)
        transition = dict(s=flat, s1=flat, a=torch.zeros(3, 16), xi=context,
                          model_valid=torch.tensor([False, True, False]))
        learner._update_wm_normalizers(transition)
        self.assertEqual(float(learner.wm.out_norm.count), 0.)
        self.assertEqual(float(learner.wm.in_norm.count), 0.)
        transition["model_valid"][2] = True
        learner._update_wm_normalizers(transition)
        self.assertEqual(float(learner.wm.out_norm.count), 1.)
        self.assertEqual(float(learner.wm.in_norm.count), 1.)
        self.assertTrue(learner.wm.out_norm.mean.isfinite().all())

    def test_legacy_checkpoint_mode_defaults_and_conflicts(self):
        cfg = VelocityWmConfig()
        self.assertEqual((cfg.wm_event_mode, cfg.wm_norm_samples, cfg.wm_push_enabled),
                         ("factorized", "historical", True))
        lifecycle = D5wWmTaskLifecycle()
        options = {}
        lifecycle.checkpoint_options(SimpleNamespace(), {"args": {}}, options)
        self.assertEqual(options["wm_event_mode"], "factorized")
        for key, value in (("wm_event_mode", "monolithic"), ("wm_norm_samples", "valid"),
                           ("wm_push_enabled", False), ("wm_input_mode", "physical")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                lifecycle.checkpoint_options(SimpleNamespace(**{key: value}), {"args": {}}, {})


if __name__ == "__main__":
    unittest.main()
