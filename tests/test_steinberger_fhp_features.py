"""Compact FHP information-set and native public-observation checks.

The optional native test adapts only game rules and card-LUT construction to
avoid the original platform-specific C++ evaluator. It executes the author's
unmodified PokerEnv, fixed-limit actions, observation code and history wrapper.
Set STEINBERGER_POKERRL_ROOT to the pinned PokerRL source checkout.
"""

import itertools
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from deep_cfr_poker.game import load_fhp_game
from deep_cfr_poker.steinberger_fhp_features import (
    SteinbergerFHPEncoder, FEATURE_SIZE, RECORD_DTYPE, REWARD_SCALE,
)

POKERRL_ROOT = os.environ.get("STEINBERGER_POKERRL_ROOT") or os.environ.get("STEINBERGER_POKERRL_SOURCE")


def make_state(key=(0, (), ()), hole=(0, 1, 2, 3), board=(4, 5, 6)):
    state = load_fhp_game().new_initial_state()
    for card in hole:
        state.apply_action(card)
    round_id, preflop, flop = key
    for action in preflop:
        state.apply_action(action)
    if round_id:
        for card in board:
            state.apply_action(card)
        for action in flop:
            state.apply_action(action)
    return state


def native_card(card):
    return (card // 4) * 4 + (3, 1, 0, 2)[card % 4]


class FHPFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = SteinbergerFHPEncoder()

    def test_all_public_histories_have_correct_player_legals_and_features(self):
        self.assertEqual(self.encoder.public_state_count, 64)
        self.assertEqual(FEATURE_SIZE, 151)
        self.assertEqual(RECORD_DTYPE.itemsize, 8)
        records = []
        for public_id, key in enumerate(self.encoder.public_keys):
            state = make_state(key)
            record = self.encoder.encode(state)
            self.assertEqual(int(record) >> 30, public_id)
            self.assertEqual(state.current_player(), self.encoder.public_players[public_id])
            features, masks = self.encoder.encode_batch(np.array([record]))
            np.testing.assert_array_equal(masks.numpy()[0], state.legal_actions_mask())
            self.assertEqual(float(features[0, :34].sum()), 4.)
            self.assertEqual(float(features[0, 56:107].sum()), 6. if key[0] else 0.)
            # One history bit per completed non-fold action, including calls.
            self.assertEqual(float(features[0, 107:].sum()), len(key[1]) + len(key[2]))
            records.append(record)
        batch, masks = self.encoder.encode_batch(np.array(records))
        self.assertEqual(tuple(batch.shape), (64, 151))
        self.assertTrue(torch.isfinite(batch).all())
        self.assertEqual(tuple(masks.shape), (64, 3))
        self.assertEqual(tuple(self.encoder.encode_batch(np.array([], dtype=np.uint64))[0].shape), (0, 151))

    def test_initial_and_flop_chip_fields_use_virtual_stack(self):
        pre, _ = self.encoder.encode_batch(self.encoder.encode(make_state()))
        expected = np.asarray([0, 50, 100, 200, 0, 100, 0], dtype=np.float64) / 20000
        np.testing.assert_array_equal(pre[0, 34:41].numpy(), expected.astype(np.float32))
        np.testing.assert_array_equal(pre[0, 50:56].numpy(),
            np.asarray([19950 / 20000, 50 / 20000, 0, 19900 / 20000, 100 / 20000, 0], dtype=np.float32))
        flop, _ = self.encoder.encode_batch(self.encoder.encode(make_state((1, (1, 1), ()))))
        np.testing.assert_array_equal(flop[0, 34:41].numpy(),
            (np.asarray([0, 50, 100, 100, 200, 0, 100], dtype=np.float64) / 20000).astype(np.float32))
        self.assertEqual(REWARD_SCALE, 4000.)

    def test_private_and_board_permutations_do_not_split_information_sets(self):
        base = make_state((1, (1, 1), (1,)), hole=(0, 9, 18, 27), board=(33, 42, 51))
        record = self.encoder.encode(base)
        for own in ((0, 9), (9, 0)):
            for board in itertools.permutations((33, 42, 51)):
                state = make_state((1, (1, 1), (1,)), hole=(*own, 18, 27), board=board)
                self.assertEqual(base.information_state_string(0), state.information_state_string(0))
                self.assertEqual(record, self.encoder.encode(state))

    def test_opponent_cards_never_enter_either_players_observation(self):
        for key in ((0, (), ()), (0, (1,), ()), (1, (1, 1), ()), (1, (1, 1), (1,))):
            state = make_state(key, hole=(0, 9, 18, 27), board=(33, 42, 51))
            player = state.current_player()
            changed = (0, 9, 20, 29) if player == 0 else (4, 13, 18, 27)
            other = make_state(key, hole=changed, board=(33, 42, 51))
            self.assertEqual(state.information_state_string(player), other.information_state_string(player))
            self.assertEqual(self.encoder.encode(state), self.encoder.encode(other))

    def test_distinct_own_cards_and_visible_histories_remain_distinct(self):
        left = self.encoder.encode(make_state(hole=(0, 9, 18, 27)))
        right = self.encoder.encode(make_state(hole=(4, 13, 18, 27)))
        self.assertNotEqual(left, right)
        # Same acting player and final contribution, different previous actions.
        keys = [(1, (1, 1), ()), (1, (2, 1), ())]
        self.assertNotEqual(self.encoder.encode(make_state(keys[0])), self.encoder.encode(make_state(keys[1])))

    def test_malformed_records_and_nondecision_states_are_rejected(self):
        record = int(self.encoder.encode(make_state()))
        invalid = [np.array([-1]), np.array([float(record)]),
                   np.array([64 << 30], dtype=np.uint64),
                   np.array([(record & ~63) | 62], dtype=np.uint64),
                   np.array([(record & ~63) | ((record >> 6) & 63)], dtype=np.uint64),
                   np.array([record & ~(63 << 12)], dtype=np.uint64)]
        for records in invalid:
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.encoder.validate_records(records)
        with self.assertRaises(ValueError):
            self.encoder.encode(load_fhp_game().new_initial_state())
        terminal = make_state().child(0)
        with self.assertRaises(ValueError):
            self.encoder.encode(terminal)

    def test_metadata_and_records_are_reproducible(self):
        other = SteinbergerFHPEncoder(load_fhp_game())
        self.assertEqual(self.encoder.metadata(), other.metadata())
        for key in self.encoder.public_keys:
            self.assertEqual(self.encoder.encode(make_state(key)), other.encode(make_state(key)))

    @unittest.skipUnless(POKERRL_ROOT, "Native PokerRL checkout not specified")
    def test_native_author_observations_and_masks_for_every_public_history(self):
        sys.path.insert(0, str(Path(POKERRL_ROOT)))
        from PokerRL.game.Poker import Poker
        from PokerRL.game._.rl_env.game_rules import FlopHoldemRules
        from PokerRL.game._.rl_env.poker_types.LimitPokerEnv import LimitPokerEnv
        from PokerRL.game._.look_up_table import _LutGetterBase
        from PokerRL.game.poker_env_args import LimitPokerEnvArgs
        from PokerRL.game.wrappers import FlatLimitPokerEnvBuilder

        pairs = np.array(list(itertools.combinations(range(52), 2)), dtype=np.int8)
        pair_to_index = {tuple(pair): index for index, pair in enumerate(pairs)}
        card_lut = np.column_stack((np.arange(52) // 4, np.arange(52) % 4)).astype(np.int8)

        class AdaptedFHP(FlopHoldemRules, LimitPokerEnv):
            N_FLOP_CARDS = N_TOTAL_BOARD_CARDS = 3
            IS_FIXED_LIMIT_GAME = True
            IS_POT_LIMIT_GAME = False
            SMALL_BLIND, BIG_BLIND, ANTE = 50, 100, 0
            SMALL_BET = BIG_BET = 100
            DEFAULT_STACK_SIZE = 20000
            EV_NORMALIZER = 10.0
            WIN_METRIC = Poker.MeasureBB
            MAX_N_RAISES_PER_ROUND = {Poker.PREFLOP: 4, Poker.FLOP: 3}
            ROUND_WHERE_BIG_BET_STARTS = Poker.TURN
            FIRST_ACTION_NO_CALL = False

            def __init__(self, env_args, lut_holder, is_evaluating):
                LimitPokerEnv.__init__(self, env_args=env_args, lut_holder=lut_holder,
                                       is_evaluating=is_evaluating)

            @staticmethod
            def get_lut_holder():
                return holder

            def get_hand_rank(self, hand_2d, board_2d):
                raise AssertionError("Observation oracle must not evaluate showdown")

        AdaptedFHP.RULES = AdaptedFHP
        getter = SimpleNamespace(rules=AdaptedFHP,
                                 get_idx_2_hole_card_LUT=lambda: pairs,
                                 get_1d_card_2_2d_card_LUT=lambda: card_lut)
        # Execute the actual author's private-card one-hot construction.
        private_lut = _LutGetterBase.get_range_idx_to_private_obs_LUT(getter)
        holder = SimpleNamespace(LUT_RANGE_IDX_TO_PRIVATE_OBS=private_lut)
        builder = FlatLimitPokerEnvBuilder(AdaptedFHP, LimitPokerEnvArgs(n_seats=2))
        self.assertEqual(builder.complete_obs_size, 151)
        self.assertEqual(builder.action_vector_size, 44)
        wrapper = builder.get_new_wrapper(is_evaluating=True)

        deals = [((0, 9, 18, 27), (33, 42, 51)), ((51, 50, 47, 46), (0, 5, 10)),
                 ((4, 5, 6, 7), (40, 41, 42))]
        for hole, board in deals:
            native_hole = [native_card(card) for card in hole]
            native_board = sorted(native_card(card) for card in board)
            remaining = native_board + [card for card in range(52)
                                        if card not in native_hole + native_board]
            for key in self.encoder.public_keys:
                wrapper.reset()
                for player in (0, 1):
                    wrapper.env.seats[player].hand = card_lut[native_hole[2 * player:2 * player + 2]].copy()
                wrapper.env.deck.deck_remaining = card_lut[remaining].copy()
                for action in key[1] + key[2]:
                    wrapper.step(action)
                state = make_state(key, hole, board)
                self.assertEqual(wrapper.env.current_player.seat_id, state.current_player())
                self.assertEqual(wrapper.env.get_legal_actions(), state.legal_actions())
                player = state.current_player()
                pair = tuple(sorted(native_hole[2 * player:2 * player + 2]))
                expected = np.concatenate((private_lut[pair_to_index[pair]], wrapper.get_current_obs()))
                actual, masks = self.encoder.encode_batch(self.encoder.encode(state))
                np.testing.assert_array_equal(actual.numpy()[0], expected,
                                              err_msg=f"native observation mismatch at {key}")
                np.testing.assert_array_equal(masks.numpy()[0], state.legal_actions_mask())
        self.assertEqual(wrapper.env.REWARD_SCALAR, REWARD_SCALE)


if __name__ == "__main__":
    unittest.main()
