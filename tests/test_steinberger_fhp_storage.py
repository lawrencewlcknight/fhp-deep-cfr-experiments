"""Literal source replay semantics and complete-history durability tests."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from deep_cfr_poker.steinberger_fhp_storage import (
    CompactAdvantageReplay, LinearHistoryArchive, LinearArchiveReader,
    sample_linear_iteration,
)


class ReplayTests(unittest.TestCase):
    def test_matches_source_acceptance_stream_and_last_accepted_iteration(self):
        actual_rng, oracle_rng = np.random.RandomState(39), np.random.RandomState(39)
        replay = CompactAdvantageReplay(7, actual_rng)
        expected, last, accepted = [], None, []
        for arrival in range(180):
            iteration = arrival // 9 + 1
            index = None
            if arrival < 7:
                index = arrival
                expected.append(None)
            elif oracle_rng.random_sample() < 7. / arrival:
                index = int(oracle_rng.randint(7))
            if index is not None:
                expected[index] = (arrival, iteration)
                last = iteration
            accepted.append(replay.add(arrival, [arrival, -arrival, 0], iteration))
            self.assertEqual(accepted[-1], index is not None)
        self.assertTrue(accepted[7], "Source denominator makes the first overflow certain to enter")
        np.testing.assert_array_equal(replay.records, [row[0] for row in expected])
        np.testing.assert_array_equal(replay.iterations, [row[1] for row in expected])
        self.assertEqual(replay.last_accepted_iteration, last)
        self.assertEqual(replay.n_entries_seen, 180)
        self.assertEqual(actual_rng.get_state()[2:], oracle_rng.get_state()[2:])
        np.testing.assert_array_equal(actual_rng.get_state()[1], oracle_rng.get_state()[1])

    def test_loss_denominator_uses_last_accepted_not_last_arrival(self):
        class Reject:
            def random_sample(self): return 1.
        replay = CompactAdvantageReplay(2, Reject())
        replay.add(1, [1, 0, 0], 1)
        replay.add(2, [2, 0, 0], 2)
        self.assertFalse(replay.add(3, [3, 0, 0], 9))
        generator = torch.Generator().manual_seed(72)
        batch = replay.sample(40, generator)
        np.testing.assert_array_equal(batch.loss_weights.numpy(), batch.records.astype(np.float32) / 2)
        self.assertEqual(replay.last_accepted_iteration, 2)

    def test_compact_lazy_and_borrowed_checkpoint_arrays(self):
        replay = CompactAdvantageReplay(100_000, np.random.RandomState(1))
        self.assertEqual(replay.records.nbytes, 0)
        for i in range(3): replay.add(i, [i, 0, 0], 1)
        state = replay.state_dict()
        self.assertTrue(np.shares_memory(state['targets'], replay.targets))
        self.assertTrue(np.shares_memory(state['records'], replay.records))
        self.assertEqual(sum(state[key].nbytes for key in ('records', 'targets', 'iterations')), 3 * 24)
        restored = CompactAdvantageReplay(100_000)
        restored.load_state_dict(state)
        self.assertFalse(np.shares_memory(restored.records, replay.records))
        np.testing.assert_array_equal(restored.records, replay.records[:3])

    def test_rejects_bad_checkpoint_before_replacing_arrays(self):
        replay = CompactAdvantageReplay(3)
        replay.add(7, [2, 1, 0], 1)
        original = replay.records.copy()
        state = copy.deepcopy(replay.state_dict())
        state['n_entries_seen'] = 0
        with self.assertRaisesRegex(ValueError, 'counters'):
            replay.load_state_dict(state)
        np.testing.assert_array_equal(replay.records, original)
        state = copy.deepcopy(replay.state_dict())
        state['last_accepted_iteration'] = 2
        with self.assertRaisesRegex(ValueError, 'denominator'):
            replay.load_state_dict(state)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.network = torch.nn.Linear(2, 3)
        self.archive = self.make_archive()

    def tearDown(self):
        self.temp.cleanup()

    def make_archive(self):
        return LinearHistoryArchive(self.root / 'archive', self.network,
            encoder_metadata={'id': 'test'}, config={'fixed': 1}, seed=3, chunk_iterations=2)

    def capture_pair(self, archive, iteration, offset=0):
        for player in range(2):
            with torch.no_grad():
                for parameter in self.network.parameters():
                    parameter.fill_(offset + iteration * 10 + player)
            archive.capture(self.network, player, iteration)

    def test_prefixes_share_float32_chunks_and_exact_weights(self):
        self.capture_pair(self.archive, 1)
        self.capture_pair(self.archive, 2)
        self.capture_pair(self.archive, 3)
        full = self.archive.checkpoint(self.root / 'policies/full.json')
        prefix = self.archive.checkpoint(self.root / 'policies/prefix.json', checkpoint=1)
        self.assertEqual(len(list((self.root / 'archive').glob('*.npy'))), 2)
        full_reader, prefix_reader = LinearArchiveReader(full), LinearArchiveReader(prefix)
        self.assertEqual(prefix_reader.count, 1)
        for player in range(2):
            for iteration in range(1, 4):
                for tensor in full_reader.weights(player, iteration).values():
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertTrue(torch.all(tensor == iteration * 10 + player))
        with self.assertRaisesRegex(ValueError, 'outside'):
            prefix_reader.weights(0, 2)

    def test_recovery_ignores_later_orphan_chunks(self):
        self.capture_pair(self.archive, 1)
        durable = copy.deepcopy(self.archive.state_dict())
        self.capture_pair(self.archive, 2, offset=100)
        orphan_manifest = self.archive.checkpoint(self.root / 'policies/orphan.json')
        old_files = set((self.root / 'archive').glob('*.npy'))
        restored = self.make_archive()
        restored.load_state_dict(durable)
        self.assertEqual(restored.count, 1)
        self.capture_pair(restored, 2, offset=200)
        recovered = restored.checkpoint(self.root / 'policies/recovered.json')
        for tensor in LinearArchiveReader(recovered).weights(1, 2).values():
            self.assertTrue(torch.all(tensor == 221))
        for tensor in LinearArchiveReader(orphan_manifest).weights(1, 2).values():
            self.assertTrue(torch.all(tensor == 121))
        self.assertTrue(old_files.issubset(set((self.root / 'archive').glob('*.npy'))))

    def test_partial_pair_and_corrupt_history_are_rejected(self):
        self.archive.capture(self.network, 0, 1)
        with self.assertRaisesRegex(RuntimeError, 'complete player pair'):
            self.archive.state_dict()
        self.archive.capture(self.network, 1, 1)
        path = self.archive.checkpoint()
        chunk = next((self.root / 'archive').glob('*.npy'))
        with chunk.open('r+b') as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'integrity'):
            LinearArchiveReader(path)

    def test_one_based_linear_draw_is_exact_for_all_tickets(self):
        class Ticket:
            def __init__(self, ticket): self.ticket = ticket
            def integers(self, total): return self.ticket
        draws = [sample_linear_iteration(Ticket(ticket), 4) for ticket in range(10)]
        self.assertEqual(draws, [1, 2, 2, 3, 3, 3, 4, 4, 4, 4])


if __name__ == '__main__':
    unittest.main()
