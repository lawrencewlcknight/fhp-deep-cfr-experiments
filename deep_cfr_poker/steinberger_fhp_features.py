"""Compact, observable FHP inputs using Steinberger's PokerRL conventions.

Adapted from PokerRL e02ea667061b96912e424231da071b6f20a262f7, specifically
PokerEnv, FlatHULimitPokerHistoryWrapper and the private-card lookup table.
The thesis game has three flop cards, fixed 100-chip raises, three raises per
round, and allows the opening call. PokerRL's feature accounting uses a virtual
20,000-chip stack and reward divisor 4,000. Neither introduces a game rule.
Private cards and board cards are sorted by PokerRL card ID: OpenSpiel exposes
card sets, so retaining hidden deal order would violate information sets.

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

from functools import lru_cache
import hashlib
import json

import numpy as np
import torch

from .game import FHP_GAME_PARAMETERS, load_fhp_game

ENCODER_ID = "steinberger_fhp_three_card_v1"
RECORD_DTYPE = np.dtype("uint64")
VIRTUAL_STARTING_STACK = 20_000
REWARD_SCALE = 4_000.0
UNDEALT_CARD = 63
PRIVATE_SIZE = 34
BOARD_SIZE = 51
TABLE_SIZE = 22
# PokerRL counts the big blind as a preflop raise. Three discretionary raises
# therefore require caps (4, 3) in its history builder, with two spare slots.
HISTORY_HALF_ROUND_SIZES = (12, 10)
HISTORY_ROUND_OFFSETS = (0, 24)
HISTORY_SIZE = 44
STATE_SIZE = TABLE_SIZE + HISTORY_SIZE
FEATURE_SIZE = PRIVATE_SIZE + BOARD_SIZE + STATE_SIZE
_SUIT_OPEN_SPIEL_TO_POKERRL = (3, 1, 0, 2)  # c,d,h,s -> h,d,s,c
_CARD_SHIFTS = np.arange(5, dtype=np.uint64) * np.uint64(6)
_CARD_FEATURES = np.zeros((64, 17), dtype=np.float32)
_CARD_FEATURES[np.arange(52), np.arange(52) // 4] = 1.0
_CARD_FEATURES[np.arange(52), 13 + np.arange(52) % 4] = 1.0
_CARD_FEATURES.flags.writeable = False


def _validate_game(game):
    params = game.get_parameters()
    if game.get_type().short_name != "universal_poker" or any(
        str(params.get(key)) != str(value) for key, value in FHP_GAME_PARAMETERS.items()
    ):
        raise ValueError("Steinberger FHP encoding requires the canonical thesis FHP game")
    if params.get("boardCards", "") or params.get("handReaches", "") or int(params.get("potSize", 0)):
        raise ValueError("Restricted board/range or initial-pot FHP games are unsupported")


def _native_card(card):
    return (int(card) // 4) * 4 + _SUIT_OPEN_SPIEL_TO_POKERRL[int(card) % 4]


def _public_features(preflop, flop, round_id, player):
    """Reconstruct native public fields without consulting private cards."""
    values = np.zeros(STATE_SIZE, dtype=np.float32)
    stacks = [VIRTUAL_STARTING_STACK - 50, VIRTUAL_STARTING_STACK - 100]
    bets = [50, 100]
    main_pot = 0
    last_action = last_actor = None
    last_amount = 0
    for round_index, actions in enumerate((preflop, flop)):
        if round_index > round_id:
            break
        if round_index:
            main_pot += sum(bets)
            bets = [0, 0]
        counts = [0, 0]
        for turn, action in enumerate(actions):
            actor = (turn + round_index) % 2
            if action not in (1, 2):
                raise ValueError("Nonterminal betting histories cannot contain folds")
            total_bet = max(bets) + (100 if action == 2 else 0)
            stacks[actor] -= total_bet - bets[actor]
            bets[actor] = total_bet
            index = (TABLE_SIZE + HISTORY_ROUND_OFFSETS[round_index]
                     + actor * HISTORY_HALF_ROUND_SIZES[round_index]
                     + 2 * counts[actor] + action - 1)
            values[index] = 1.0
            counts[actor] += 1
            last_action, last_actor, last_amount = action, actor, total_bet
    # This is PokerRL's generic min-raise observable, not its fixed bet action.
    min_raise = max(bets) + max(max(bets) - min(bets), 100)
    values[:7] = np.asarray(
        [0, 50, 100, min_raise, main_pot, max(bets), last_amount], dtype=np.float64
    ) / VIRTUAL_STARTING_STACK
    if last_action is not None:
        values[7 + last_action] = 1.0
        values[10 + last_actor] = 1.0
    values[12 + player] = 1.0
    values[14 + round_id] = 1.0
    for seat in (0, 1):
        values[16 + 3 * seat:19 + 3 * seat] = (
            stacks[seat] / VIRTUAL_STARTING_STACK,
            bets[seat] / VIRTUAL_STARTING_STACK,
            float(stacks[seat] == 0),
        )
    return values


@lru_cache(maxsize=1)
def _betting_table():
    """Enumerate only the small public betting tree, using one arbitrary deal."""
    game = load_fhp_game()
    _validate_game(game)
    initial = game.new_initial_state()
    while initial.is_chance_node():
        initial.apply_action(initial.chance_outcomes()[0][0])
    rows = {}

    def visit(state, preflop, flop, round_id):
        if state.is_terminal():
            return
        if state.is_chance_node():
            state = state.clone()
            while state.is_chance_node():
                state.apply_action(state.chance_outcomes()[0][0])
            round_id = 1
        player = int(state.current_player())
        key = (round_id, preflop, flop)
        rows[key] = (_public_features(preflop, flop, round_id, player),
                     np.asarray(state.legal_actions_mask(), dtype=np.float32), player)
        for action in state.legal_actions():
            visit(state.child(action),
                  preflop + (action,) if round_id == 0 else preflop,
                  flop + (action,) if round_id == 1 else flop, round_id)

    visit(initial, (), (), 0)
    keys = tuple(sorted(rows))
    if len(keys) >= 2 ** 16:
        raise AssertionError("Public betting table exceeds its compact ID allocation")
    states = np.stack([rows[key][0] for key in keys])
    masks = np.stack([rows[key][1] for key in keys])
    players = np.asarray([rows[key][2] for key in keys], dtype=np.int8)
    rounds = np.asarray([key[0] for key in keys], dtype=np.int8)
    for array in (states, masks, players, rounds):
        array.flags.writeable = False
    return keys, states, masks, players, rounds


class SteinbergerFHPEncoder:
    """Eight-byte observable records; vectorized decoding without infoset tables.

    Bits 0:30 store two private and three board card IDs (six bits each).
    Bits 30:46 store a stable public betting-state ID. Unused high bits are zero.
    A card ID is rank*4+suit in PokerRL order; 63 means an undealt board card.
    Opponent cards and undealt future cards never enter the record.
    """

    feature_size = input_size = policy_size = FEATURE_SIZE
    private_size = PRIVATE_SIZE
    board_size = BOARD_SIZE
    state_size = STATE_SIZE
    n_actions = 3
    board_start = PRIVATE_SIZE + TABLE_SIZE
    record_dtype = RECORD_DTYPE
    reward_scale = REWARD_SCALE

    def __init__(self, game=None):
        if game is not None:
            _validate_game(game)
        keys, states, masks, players, rounds = _betting_table()
        self.public_keys = keys
        self.public_features = states
        self.legal_masks = masks
        self.public_players = players
        self.public_rounds = rounds
        self.public_state_count = len(keys)
        self.key_to_public_id = {key: index for index, key in enumerate(keys)}
        self._table_digest = hashlib.sha256(
            json.dumps(keys, separators=(",", ":")).encode()
            + states.tobytes() + masks.tobytes()
        ).hexdigest()

    def metadata(self):
        return dict(
            id=ENCODER_ID, version=1, feature_size=FEATURE_SIZE,
            private_size=PRIVATE_SIZE, board_size=BOARD_SIZE, state_size=STATE_SIZE,
            history_size=HISTORY_SIZE, virtual_starting_stack=VIRTUAL_STARTING_STACK,
            reward_scale=REWARD_SCALE, record_dtype="uint64", record_bytes=8,
            card_order="rank_then_pokerrl_suit_h_d_s_c_sorted_within_hole_and_board",
            undealt_card=UNDEALT_CARD, public_state_count=self.public_state_count,
            public_table_sha256=self._table_digest,
        )

    def encode(self, state):
        if state.is_terminal() or state.is_chance_node():
            raise ValueError("FHP observations require a player decision node")
        player = int(state.current_player())
        if player not in (0, 1):
            raise ValueError("FHP requires two players")
        history = state.full_history()
        if len(history) < 4 or any(item.player != -1 for item in history[:4]):
            raise ValueError("Unexpected FHP private-card dealing sequence")
        # OpenSpiel deals the first two private cards to seat 0, then two to 1.
        # Deliberately inspect only the acting player's two private deal actions.
        cards = sorted(_native_card(item.action) for item in history[2 * player:2 * player + 2])
        preflop, flop, board = [], [], []
        for item in history[4:]:
            if item.player == -1:
                board.append(_native_card(item.action))
            elif board:
                flop.append(int(item.action))
            else:
                preflop.append(int(item.action))
        if len(board) not in (0, 3):
            raise ValueError("Decision state has an incomplete or unsupported flop")
        round_id = int(bool(board))
        key = (round_id, tuple(preflop), tuple(flop))
        try:
            public_id = self.key_to_public_id[key]
        except KeyError as exc:
            raise ValueError("Betting history is outside canonical FHP") from exc
        if player != self.public_players[public_id]:
            raise ValueError("Betting history and acting player disagree")
        cards += sorted(board) if board else [UNDEALT_CARD] * 3
        record = int(public_id) << 30
        for position, card in enumerate(cards):
            record |= int(card) << (position * 6)
        return np.uint64(record)

    encode_state = encode

    def _unpack(self, records):
        if isinstance(records, torch.Tensor):
            records = records.detach().cpu().numpy()
        records = np.asarray(records)
        if records.ndim == 0:
            records = records.reshape(1)
        if records.ndim != 1 or records.dtype.kind not in "iu":
            raise ValueError("Compact FHP records must be a one-dimensional integer array")
        if records.dtype.kind == "i" and np.any(records < 0):
            raise ValueError("Compact FHP records cannot be negative")
        records = records.astype(np.uint64, copy=False)
        cards = ((records[:, None] >> _CARD_SHIFTS) & np.uint64(63)).astype(np.int64)
        public_ids = records >> np.uint64(30)
        if np.any(public_ids >= self.public_state_count):
            raise ValueError("Compact FHP record has an unknown public-state ID")
        public_ids = public_ids.astype(np.int64)
        if np.any(cards[:, :2] >= 52) or np.any(cards[:, 0] >= cards[:, 1]):
            raise ValueError("Compact FHP private cards must be distinct, sorted card IDs")
        postflop = self.public_rounds[public_ids] == 1
        if np.any(cards[~postflop, 2:] != UNDEALT_CARD):
            raise ValueError("Preflop record exposes future board cards")
        board = cards[postflop, 2:]
        if np.any(board >= 52) or np.any(np.diff(board, axis=1) <= 0):
            raise ValueError("Flop cards must be three distinct, sorted card IDs")
        if np.any(cards[postflop, :2, None] == board[:, None, :]):
            raise ValueError("Private and board cards overlap")
        return cards, public_ids

    def validate_records(self, records):
        self._unpack(records)

    def encode_batch(self, records, device="cpu"):
        cards, public_ids = self._unpack(records)
        n = len(cards)
        private = _CARD_FEATURES[cards[:, :2]].reshape(n, PRIVATE_SIZE)
        board = _CARD_FEATURES[cards[:, 2:]].reshape(n, BOARD_SIZE)
        state = self.public_features[public_ids]
        features = np.concatenate((private, state[:, :TABLE_SIZE], board,
                                   state[:, TABLE_SIZE:]), axis=1)
        masks = self.legal_masks[public_ids].copy()
        return torch.from_numpy(features).to(device), torch.from_numpy(masks).to(device)

    decode_batch = encode_batch


__all__ = ["SteinbergerFHPEncoder", "RECORD_DTYPE", "REWARD_SCALE", "FEATURE_SIZE",
           "VIRTUAL_STARTING_STACK", "PRIVATE_SIZE", "BOARD_SIZE", "STATE_SIZE"]
