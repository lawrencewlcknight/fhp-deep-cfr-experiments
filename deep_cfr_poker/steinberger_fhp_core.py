"""Steinberger's released FHP neural architecture and optimizer equations.

Adapted from Eric Steinberger's Deep-CFR 2e664ebbe5bf3c8f8ab56057205cbe4c2c7baeb5
and PokerRL e02ea667061b96912e424231da071b6f20a262f7 (MIT licensed).
HistoricalAdam re-expresses the equations of PyTorch 0.4.1's Adam; the denominator
uses the uncorrected second moment. Fit orchestration must initialize a fresh
network and optimizer, average all logical-worker gradients, then clip once.

Copyright (c) 2019 Eric Steinberger
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .steinberger_fhp_features import BOARD_SIZE, PRIVATE_SIZE, STATE_SIZE, TABLE_SIZE


class _CardAndStateBody(nn.Module):
    def __init__(self, private_size, board_size, state_size, card_width, width):
        super().__init__()
        self.private_size = private_size
        self.board_start = private_size + TABLE_SIZE
        self.board_stop = self.board_start + board_size
        # Names and construction order intentionally match native PokerRL.
        self._priv_cards = nn.Linear(private_size, width)
        self._board_cards = nn.Linear(board_size, width)
        self.cards_fc_1 = nn.Linear(2 * width, card_width)
        self.cards_fc_2 = nn.Linear(card_width, card_width)
        self.cards_fc_3 = nn.Linear(card_width, width)
        self.hist_and_state_1 = nn.Linear(state_size, width)
        self.hist_and_state_2 = nn.Linear(width, width)
        self.final_fc_1 = nn.Linear(2 * width, width)
        self.final_fc_2 = nn.Linear(width, width)

    def forward(self, features):
        private = features[:, :self.private_size]
        board = features[:, self.board_start:self.board_stop]
        state = torch.cat((features[:, self.private_size:self.board_start],
                           features[:, self.board_stop:]), dim=-1)
        private = torch.relu(self._priv_cards(private))
        board = torch.relu(self._board_cards(board))
        cards = torch.relu(self.cards_fc_1(torch.cat((private, board), dim=-1)))
        cards = torch.relu(self.cards_fc_2(cards) + cards)
        cards = self.cards_fc_3(cards)
        history = torch.relu(self.hist_and_state_1(state))
        history = self.hist_and_state_2(history) + history
        merged = torch.relu(torch.cat((cards, history), dim=-1))
        first = torch.relu(self.final_fc_1(merged))
        final = torch.relu(self.final_fc_2(first) + first)
        final = final - final.mean(dim=-1).unsqueeze(-1)
        # Literal author normalization: sample standard deviation, no epsilon,
        # no affine parameters. Failure on nonfinite loss is the trainer's job.
        return final / final.std(dim=-1, correction=1).unsqueeze(-1)


class SteinbergerFHPValueNet(nn.Module):
    """192-wide card block, 64-wide state/merge/dueling branches by default.

    Accepts the concatenated private/public layout of SteinbergerFHPEncoder.
    Native PokerRL state dictionaries have identical names and compatible sizes
    when its game builder is configured with the same observation dimensions.
    """

    def __init__(self, encoder=None, *, card_width=192, width=64):
        super().__init__()
        if isinstance(card_width, bool) or int(card_width) != card_width or card_width < 1:
            raise ValueError("Card width must be a positive integer")
        if isinstance(width, bool) or int(width) != width or width < 2:
            raise ValueError("State width must be an integer of at least two")
        private_size = PRIVATE_SIZE if encoder is None else encoder.private_size
        board_size = BOARD_SIZE if encoder is None else encoder.board_size
        state_size = STATE_SIZE if encoder is None else encoder.state_size
        self._mpm = _CardAndStateBody(private_size, board_size, state_size,
                                      int(card_width), int(width))
        self._adv_layer = nn.Linear(width, width)
        self._state_v_layer = nn.Linear(width, width)
        self._adv = nn.Linear(width, 3)
        self._v = nn.Linear(width, 1)

    def forward(self, features: Tensor, legal_action_masks: Tensor) -> Tensor:
        shared = self._mpm(features)
        advantage = self._adv(torch.relu(self._adv_layer(shared)))
        advantage = advantage * legal_action_masks
        mean = (advantage.sum(dim=1) / legal_action_masks.sum(dim=1)).unsqueeze(1)
        advantage = (advantage - mean) * legal_action_masks
        value = self._v(torch.relu(self._state_v_layer(shared))).expand_as(advantage)
        return (value + advantage) * legal_action_masks


def regret_matching(predictions: Tensor, legal_action_masks: Tensor) -> Tensor:
    positive = torch.relu(predictions * legal_action_masks)
    total = positive.sum(dim=-1, keepdim=True)
    best = torch.where(legal_action_masks.bool(), predictions,
                       torch.full_like(predictions, -10e20)).argmax(dim=-1, keepdim=True)
    fallback = torch.zeros_like(predictions).scatter_(-1, best, 1.0)
    return torch.where(total > 0, positive / total, fallback)


def weighted_regret_loss(predictions: Tensor, targets: Tensor, loss_weights: Tensor) -> Tensor:
    """Mean weighted MSE over batch and all three actions, not weight-normalized."""
    return torch.mean(loss_weights.unsqueeze(-1).expand_as(targets) * (predictions - targets) ** 2)


@torch.no_grad()
def historical_clip_grad_norm_(parameters, max_norm=10.0):
    """PyTorch 0.4.1 global L2 clipping, with fail-fast nonfinite checks.

    Call only after averaging logical-worker gradients. The historical code
    accumulates squared per-parameter norms as Python floats and adds 1e-6 to
    the global norm before computing the clipping coefficient.
    """
    if not math.isfinite(max_norm) or max_norm < 0:
        raise ValueError("Gradient clipping norm must be finite and nonnegative")
    if isinstance(parameters, Tensor):
        parameters = [parameters]
    parameters = [parameter for parameter in parameters if parameter.grad is not None]
    total_norm = math.sqrt(sum(parameter.grad.norm(2).item() ** 2 for parameter in parameters))
    if not math.isfinite(total_norm):
        raise FloatingPointError("Non-finite Steinberger gradient norm")
    coefficient = max_norm / (total_norm + 1e-6)
    if coefficient < 1:
        for parameter in parameters:
            parameter.grad.mul_(coefficient)
    return total_norm


class HistoricalAdam(Optimizer):
    """The tested Leduc port's PyTorch 0.4.1 Adam equations, unchanged."""

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        if not math.isfinite(lr) or not math.isfinite(eps) or lr < 0 or eps < 0:
            raise ValueError("Invalid Adam learning rate or epsilon")
        if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError("Invalid Adam betas")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("HistoricalAdam does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"] += 1
                first, second = state["exp_avg"], state["exp_avg_sq"]
                first.mul_(beta1).add_(gradient, alpha=1 - beta1)
                second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                denominator = second.sqrt().add_(group["eps"])
                step_size = (group["lr"] * math.sqrt(1 - beta2 ** state["step"])
                             / (1 - beta1 ** state["step"]))
                parameter.addcdiv_(first, denominator, value=-step_size)
        return loss


__all__ = ["SteinbergerFHPValueNet", "HistoricalAdam", "regret_matching",
           "weighted_regret_loss", "historical_clip_grad_norm_"]
