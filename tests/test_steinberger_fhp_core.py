"""Neural/optimizer fidelity checks; native checks use STEINBERGER_POKERRL_ROOT."""

import copy
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from deep_cfr_poker import steinberger_fhp_core as core
from deep_cfr_poker.steinberger_fhp_features import SteinbergerFHPEncoder

POKERRL_ROOT = os.environ.get("STEINBERGER_POKERRL_ROOT") or os.environ.get("STEINBERGER_POKERRL_SOURCE")


class FHPNetworkTests(unittest.TestCase):
    def test_default_architecture_and_normalization(self):
        net = core.SteinbergerFHPValueNet()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 109188)
        self.assertEqual(tuple(net._mpm.cards_fc_2.weight.shape), (192, 192))
        self.assertEqual(tuple(net._mpm._board_cards.weight.shape), (64, 51))
        output = net._mpm(torch.randn(7, 151))
        torch.testing.assert_close(output.mean(-1), torch.zeros(7), atol=1e-7, rtol=0)
        torch.testing.assert_close(output.std(-1, correction=1), torch.ones(7))

    def test_dueling_scalar_head_and_raw_regret_fallback(self):
        net = core.SteinbergerFHPValueNet()
        with torch.no_grad():
            net._adv.weight.zero_()
            net._adv.bias.copy_(torch.tensor([1., 3., 100.]))
            net._v.weight.zero_()
            net._v.bias.fill_(2.)
        masks = torch.tensor([[1., 1., 0.]])
        torch.testing.assert_close(net(torch.randn(1, 151), masks), torch.tensor([[1., 3., 0.]]))
        masks = torch.tensor([[1., 1., 0.], [1., 1., 0.], [0., 1., 1.]])
        predictions = torch.tensor([[2., 6., 900.], [-4., -2., 900.], [0., 0., 0.]])
        torch.testing.assert_close(core.regret_matching(predictions, masks),
                                   torch.tensor([[.25, .75, 0.], [0., 1., 0.], [0., 1., 0.]]))

    def test_weighted_loss_retains_all_three_action_denominator(self):
        pred = torch.tensor([[1., 2., 0.], [3., 0., 0.]], requires_grad=True)
        targets = torch.zeros_like(pred)
        loss = core.weighted_regret_loss(pred, targets, torch.tensor([.25, 1.]))
        self.assertAlmostEqual(loss.item(), (5 * .25 + 9) / 6, places=6)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[.5, 1., 0.], [6., 0., 0.]]) / 6)

    @unittest.skipUnless(POKERRL_ROOT, "Native PokerRL checkout not specified")
    def test_native_initialization_forward_loss_and_every_gradient(self):
        source = Path(POKERRL_ROOT) / "PokerRL/rl/neural"

        def load(name):
            spec = importlib.util.spec_from_file_location("native_fhp_" + name, source / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        body, head = load("MainPokerModuleFLAT"), load("DuelingQNet")
        encoder = SteinbergerFHPEncoder()
        private = np.zeros((4, 34), dtype=np.float32)
        for i, pair in enumerate(((0, 5), (9, 40), (22, 25), (48, 51))):
            for slot, card in enumerate(pair):
                private[i, 17 * slot + card // 4] = 1
                private[i, 17 * slot + 13 + card % 4] = 1
        env = SimpleNamespace(N_SEATS=2, N_ACTIONS=3, complete_obs_size=151,
                              pub_obs_size=117, priv_obs_size=34,
                              obs_board_idxs=list(range(22, 73)), obs_size_board=51,
                              lut_holder=SimpleNamespace(LUT_RANGE_IDX_TO_PRIVATE_OBS=private))
        args = head.DuelingQArgs(n_units_final=64,
            mpm_args=body.MPMArgsFLAT(use_pre_layers=True, card_block_units=192,
                                    other_units=64, normalize=True))
        torch.manual_seed(719)
        native = head.DuelingQNet(env_bldr=env, q_args=args, device="cpu")
        torch.manual_seed(719)
        port = core.SteinbergerFHPValueNet(encoder)
        self.assertEqual(tuple(native.state_dict()), tuple(port.state_dict()))
        for name, value in native.state_dict().items():
            torch.testing.assert_close(port.state_dict()[name], value, atol=0, rtol=0)
        public = torch.randn(4, 117)
        features = torch.cat((torch.from_numpy(private), public), dim=1)
        masks = torch.tensor([[1., 1., 1.], [0., 1., 1.], [1., 1., 0.], [1., 1., 1.]])
        expected = native(pub_obses=public, range_idxs=torch.arange(4), legal_action_masks=masks)
        actual = port(features, masks)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        target = torch.randn(4, 3) * masks
        weights = torch.tensor([.1, .4, .7, 1.])
        # Literal PokerRL.rl.rl_util.str_to_loss_cls('weighted_mse') expression.
        native_loss = torch.mean(weights[:, None].expand_as(target) * ((expected - target) ** 2))
        actual_loss = core.weighted_regret_loss(actual, target, weights)
        torch.testing.assert_close(actual_loss, native_loss, atol=0, rtol=0)
        native_loss.backward()
        actual_loss.backward()
        for name, parameter in native.named_parameters():
            torch.testing.assert_close(dict(port.named_parameters())[name].grad,
                                       parameter.grad, atol=0, rtol=0)


class HistoricalOptimizerTests(unittest.TestCase):
    def test_old_adam_equations_and_state_restore(self):
        value = torch.nn.Parameter(torch.tensor([.2, -.3], dtype=torch.float64))
        optimizer = core.HistoricalAdam([value])
        expected = [.2, -.3]
        first, second = [0., 0.], [0., 0.]
        gradients = [[1e-10, -3e-9], [.3, -.8], [-1., .25], [.01, .02]]
        for step, gradient in enumerate(gradients, start=1):
            value.grad = torch.tensor(gradient, dtype=torch.float64)
            optimizer.step()
            for i, g in enumerate(gradient):
                first[i] = .9 * first[i] + .1 * g
                second[i] = .999 * second[i] + .001 * g * g
                expected[i] -= (.001 * math.sqrt(1 - .999 ** step) / (1 - .9 ** step)
                                * first[i] / (math.sqrt(second[i]) + 1e-8))
            torch.testing.assert_close(value, torch.tensor(expected, dtype=torch.float64), atol=1e-15, rtol=0)
            if step == 2:
                new_optimizer = core.HistoricalAdam([value])
                new_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
                optimizer = new_optimizer

    def test_clip_after_gradient_average_and_nonfinite_failure(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        worker_gradients = [torch.tensor([100., 0.]), torch.tensor([-80., 20.])]
        parameter.grad = torch.stack(worker_gradients).mean(0)
        before = parameter.grad.clone()
        norm = core.historical_clip_grad_norm_([parameter], 10.)
        expected_norm = before.norm().item()
        self.assertEqual(norm, expected_norm)
        torch.testing.assert_close(parameter.grad, before * (10 / (expected_norm + 1e-6)), atol=0, rtol=0)
        # Averaging clipped local gradients is a different, incorrect update.
        local_average = torch.stack([g * min(1., 10 / (g.norm().item() + 1e-6))
                                     for g in worker_gradients]).mean(0)
        self.assertFalse(torch.allclose(parameter.grad, local_average))
        parameter.grad = torch.tensor([float("nan"), 1.])
        with self.assertRaises(FloatingPointError):
            core.historical_clip_grad_norm_([parameter])


if __name__ == "__main__":
    unittest.main()
