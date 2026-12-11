"""Simulator-free checks for the Titatit transition ablation."""
import math
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import torch

from basic_loco_lib import ASSETS_DIR
from basic_loco_lib.algo.surpermimic.geometry import flatten_state, matmul, so3_exp
from basic_loco_lib.algo.surpermimic.networks import Critic
from basic_loco_lib.envs.basic.surpermimic.agent_cfg import velocity_wm_config
from basic_loco_lib.envs.basic.surpermimic.agents.learner import VelocityWmLearner, parameter_hash
from basic_loco_lib.envs.basic.surpermimic.diff.dynamics import validate_transition_checkpoint
from basic_loco_lib.envs.basic.surpermimic.diff.kinematics import D5wKinematics
from basic_loco_lib.envs.basic.surpermimic.diff.mdp import VelocityMdp
from basic_loco_lib.envs.basic.surpermimic.diff.rollout_audit import audit_rollout
from basic_loco_lib.envs.basic.surpermimic.diff.terrain import GlobalHeightField, TERRAIN_CONTEXT_DIM
from basic_loco_lib.envs.basic.surpermimic.lifecycle import D5wWmTaskLifecycle


MODES = ('velocity_increment', 'full_state_increment')
TASK = 'Titatit-Velocity-Rough-WM-Warp'


class TitatitTransitionTest(unittest.TestCase):
    def learner(self, mode, *, geometry='none', input_mode='physical'):
        # Use representative PPO domain data and the real Titatit geometry.
        terrain_offset = 92 + 2 + 17 * 13
        terrain = GlobalHeightField(torch.arange(64.).expand(64, -1) * .001, (-3, -3), .1)
        learner = VelocityWmLearner.__new__(VelocityWmLearner)
        learner.cfg = velocity_wm_config(task_id=TASK, wm_transition_mode=mode, wm_geometry_mode=geometry,
                                         wm_input_mode=input_mode, wm_hidden=(16, 16), wm_window=2)
        learner.mdp = SimpleNamespace(
            num_joints=16, context_dim=terrain_offset + TERRAIN_CONTEXT_DIM,
            dt=.02, substeps=10, obs_dim=61,
            kin=D5wKinematics(ASSETS_DIR / 'titatit/urdf/titatit_wm.urdf'),
            ppo_alignment=dict(terrain_offset=terrain_offset, num_bodies=17, base_index=0),
            terrain_field=terrain, normalize_context=lambda context: context,
        )
        learner.wm = learner._make_world_model()
        return learner

    def batch(self, wm, size=3):
        p = torch.tensor([.3, .1, .5]).repeat(size, 1)
        r = so3_exp(torch.tensor([.1, -.2, .4])).expand(size, -1, -1)
        v = torch.linspace(-.1, .2, size * 3).reshape(size, 3)
        w = v.flip(-1)
        q = torch.linspace(-.7, .7, 16).repeat(size, 1)
        qd = q * .1
        state = (p, r, v, w, q, qd)
        target = (p + .01, matmul(r, so3_exp(w * .03)), v + .1, w - .1, q + .02, qd + .3)
        action = q * .4
        context = torch.zeros(size, wm.context_dim)
        return state, target, action, context

    def test_target_dimensions_and_finite_step(self):
        for mode, width in zip(MODES, (22, 44)):
            wm = self.learner(mode).wm
            self.assertEqual(wm.net[-1].out_features, width)
            for batch_size in (1, 3, 7):
                with self.subTest(mode=mode, batch_size=batch_size):
                    state, target, action, context = self.batch(wm, batch_size)
                    y = wm.targets(state, target)
                    self.assertEqual(y.shape, (batch_size, width))
                    self.assertTrue(y.isfinite().all())
                    prediction = wm.step(state, action, context, force_fp32=True)
                    self.assertEqual(len(prediction), 6)
                    for x, expected in zip(prediction, state):
                        self.assertEqual(x.shape, expected.shape)
                        self.assertTrue(x.isfinite().all())

    def test_full_state_target_inverts_transition(self):
        wm = self.learner(MODES[1]).wm
        state, target, action, context = self.batch(wm, 1)
        wm.out_norm.update(wm.targets(state, target))
        for actual, expected in zip(wm.step(state, action, context), target):
            torch.testing.assert_close(actual, expected)

    def test_actions_and_model_receive_gradients_after_fit(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                wm = self.learner(mode).wm
                state, target, action, context = self.batch(wm)
                action.requires_grad_()
                optimizer = torch.optim.Adam(wm.parameters(), lr=.01)
                fitted = wm.step(state, action, context)
                loss = wm.weighted_sq_error(fitted, target).mean()
                loss += wm.contact_force_encoded(state, action, context).square().mean()
                loss += wm.termination_logits(state, context).square().mean()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                action.grad = None
                wm.weighted_sq_error(wm.step(state, action, context), target).mean().backward()
                self.assertTrue(action.grad.isfinite().all())
                self.assertGreater(action.grad.norm().item(), 0)
                for parameter in wm.net.parameters():
                    self.assertTrue(parameter.grad.isfinite().all())
                    self.assertGreater(parameter.grad.norm().item(), 0)

    def test_identical_inputs_and_applied_delay(self):
        for geometry in ('none', 'wheel_geometry'):
            for input_mode in ('physical', 'legacy'):
                with self.subTest(geometry=geometry, input_mode=input_mode):
                    a, b = [self.learner(m, geometry=geometry, input_mode=input_mode).wm for m in MODES]
                    state, _, action, context = self.batch(a)
                    context[:, 35] = torch.arange(3)
                    context[:, 3:19] = .25
                    context[:, 19:35] = -.5
                    context[:, 36:80] = .13
                    before = a.inputs(state, action, context)
                    torch.testing.assert_close(before, b.inputs(state, action, context), atol=0, rtol=0)
                    expected = torch.stack((action[0], context[1, 3:19], context[2, 19:35]))
                    action_slice = slice(13 + 32, 13 + 48)
                    torch.testing.assert_close(before[:, action_slice], expected if input_mode == 'physical' else action)

    def test_filter_uses_previous_raw_action_and_preserves_delay_and_input_width(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                learner = self.learner(mode)
                original_width = learner.wm.in_dim
                spec = learner.mdp
                offset = spec.ppo_alignment["terrain_offset"]
                spec.ppo_alignment.update(
                    action_filter_offset=offset, action_filter_previous_weight=.2,
                    terrain_offset=offset+16, context_dim=spec.context_dim+16,
                )
                spec.context_dim += 16
                wm = learner.wm = learner._make_world_model()
                state, _, _, context = self.batch(wm)
                mdp = VelocityMdp(
                    state[4][0], torch.ones(16, 2), kinematics=spec.kin,
                    ppo_alignment=spec.ppo_alignment, rough_terrain=True, terrain_field=spec.terrain_field,
                )
                self.assertEqual(wm.in_dim, original_width)
                context[:, 35] = torch.arange(3)
                previous_raw = torch.zeros(16)
                queue = [torch.zeros(16), torch.zeros(16)]
                with patch("basic_loco_lib.envs.basic.surpermimic.diff.ppo_context.advance_commands",
                           side_effect=lambda c, *args: c):
                    for value in (2., -1., 3., 0.):
                        current = torch.full((16,), value)
                        action = current.expand(3, -1)
                        expected_queue = [.8*current + .2*previous_raw, *queue]
                        expected = torch.stack(expected_queue)
                        torch.testing.assert_close(mdp.applied_action(context, action), expected)
                        inputs = wm.inputs(state, action, context)
                        torch.testing.assert_close(inputs[:, 45:61], expected)
                        self.assertEqual(inputs.shape[-1], original_width)
                        self.assertTrue(wm.contact_force_encoded(state, action, context).isfinite().all())
                        self.assertTrue(wm.termination_logits(state, context).isfinite().all())
                        context = mdp.next_context(context, action, state, torch.zeros(3, 8))
                        torch.testing.assert_close(context[:, offset:offset+16], action)
                        previous_raw = current
                        queue = expected_queue[:2]
                states = flatten_state(state)[:, None].expand(-1, 2, -1)
                actions = action[:, None].expand(-1, 2, -1)
                contexts = context[:, None].expand(-1, 2, -1)
                compiled = torch.compile(learner._wm_rollout, fullgraph=True, backend="aot_eager")
                for eager, actual in zip(learner._wm_rollout(states, actions, contexts),
                                         compiled(states, actions, contexts)):
                    torch.testing.assert_close(eager, actual)

    def test_normalizers_and_disk_round_trip(self):
        for mode, width in zip(MODES, (22, 44)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                wm = self.learner(mode).wm
                state, target, action, context = self.batch(wm, 7)
                inputs = wm.inputs(state, action, context)
                targets = wm.targets(state, target)
                wm.in_norm.update(inputs)
                wm.out_norm.update(targets)
                self.assertEqual(wm.out_norm.mean.shape, (width,))
                torch.testing.assert_close(wm.out_norm.mean, targets.mean(0))
                torch.testing.assert_close(wm.in_norm.mean, inputs.mean(0))
                path = Path(directory) / 'model.pt'
                torch.save({'args': {'wm_transition_mode': mode}, 'wm': wm.state_dict()}, path)
                checkpoint = torch.load(path, weights_only=True)
                validate_transition_checkpoint(checkpoint['args'], mode)
                restored = self.learner(mode).wm
                restored.load_state_dict(checkpoint['wm'])
                for key, value in wm.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)

    def test_wheel_error_wraps_both_modes(self):
        for mode in MODES:
            wm = self.learner(mode).wm
            state, _, _, _ = self.batch(wm)
            q = state[4].clone()
            q[:, 0] += 2 * math.pi
            q[:, 12:] += 2 * math.pi
            shifted = (*state[:4], q, state[5])
            torch.testing.assert_close(wm.state_error(shifted, state)[:, 24:28], torch.zeros(3, 4), atol=1e-6, rtol=0)
            torch.testing.assert_close(wm.weighted_sq_error(shifted, state)[:, 30:34],
                                       torch.zeros(3, 4), atol=1e-8, rtol=0)
            self.assertTrue((wm.state_error(shifted, state)[:, 12] > 6).all())

    def test_incompatible_checkpoint_modes_are_rejected(self):
        a, b = [self.learner(mode) for mode in MODES]
        for source, destination in ((a, b), (b, a)):
            with self.assertRaisesRegex(ValueError, 'output dimension differs'):
                destination.wm.load_state_dict(source.wm.state_dict())
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'model.pt'
                torch.save({'args': {'wm_transition_mode': source.cfg.wm_transition_mode}}, path)
                with self.assertRaisesRegex(ValueError, 'transition mode differs'):
                    destination.load(path)
        lifecycle = D5wWmTaskLifecycle()
        options = {}
        lifecycle.checkpoint_options(SimpleNamespace(wm_transition_mode=None), {'args': {}}, options)
        self.assertEqual(options['wm_transition_mode'], MODES[0])
        with self.assertRaisesRegex(ValueError, 'transition mode differs'):
            lifecycle.checkpoint_options(SimpleNamespace(wm_transition_mode=MODES[1]), {'args': {}}, {})

    def test_paired_actor_critic_and_auxiliary_initialization(self):
        def initialize(mode):
            torch.manual_seed(123)
            learner = self.learner(mode)
            actor = learner._make_policy()
            critic = Critic(251)
            return tuple(map(parameter_hash, (actor, critic, learner.wm.termination_net,
                                              learner.wm.contact_force_net, learner.wm.net[:-1]))), torch.rand(4)

        a, rng_a = initialize(MODES[0])
        b, rng_b = initialize(MODES[1])
        self.assertEqual(a, b)
        torch.testing.assert_close(rng_a, rng_b, atol=0, rtol=0)

    def test_heldout_rollout_horizons_exclude_resets_and_invalid_steps(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                learner = self.learner(mode)
                state, target, action, context = self.batch(learner.wm)
                window = {
                    's': flatten_state(state)[:, None].expand(-1, 32, -1),
                    's1': flatten_state(target)[:, None].expand(-1, 32, -1),
                    'a': action[:, None].expand(-1, 32, -1),
                    'xi': context[:, None].expand(-1, 32, -1),
                    'done': torch.zeros(3, 32, dtype=torch.bool),
                    'model_valid': torch.ones(3, 32, dtype=torch.bool),
                }
                window['done'][0, 7] = True
                window['model_valid'][1, 15] = False
                learner.mdp.rough_terrain = True
                learner.mdp.terrain_offset = learner.wm.terrain_offset
                _, metrics = audit_rollout(learner.wm, learner.mdp, window, compare_rewards=False)
                for horizon, count in ((8, 3), (16, 1), (32, 1)):
                    self.assertEqual(metrics[f'WM/audit_h{horizon}_valid_samples'].item(), count)
                    self.assertTrue(metrics[f'WM/audit_h{horizon}_nominal_loss'].isfinite())

    def test_eager_and_compiled_rollout(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                learner = self.learner(mode)
                # Exercise learned increments beyond the zero-output initialization.
                with torch.no_grad():
                    learner.wm.net[-1].weight.normal_(std=.01)
                state, _, action, context = self.batch(learner.wm)
                states = flatten_state(state)[:, None].expand(-1, 2, -1)
                actions = action[:, None].expand(-1, 2, -1)
                contexts = context[:, None].expand(-1, 2, -1)
                eager = learner._wm_rollout(states, actions, contexts)
                compiled = torch.compile(learner._wm_rollout, fullgraph=True,
                                         backend=os.environ.get('WM_TEST_COMPILE_BACKEND', 'aot_eager'))
                for expected, actual in zip(eager, compiled(states, actions, contexts)):
                    self.assertTrue(actual.isfinite().all())
                    torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()
