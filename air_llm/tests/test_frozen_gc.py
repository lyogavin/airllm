import gc
import unittest

from airllm.utils import frozen_gc


class TestFrozenGc(unittest.TestCase):
    """
    The per-layer gc.collect() walked every object in the process. frozen_gc() parks the
    pre-existing ones for the duration of a forward pass and must leave no trace afterwards.
    """

    def tearDown(self):
        gc.unfreeze()

    def test_freezes_inside_and_restores_after(self):
        self.assertEqual(gc.get_freeze_count(), 0)
        with frozen_gc():
            self.assertGreater(gc.get_freeze_count(), 0)
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_restores_when_the_body_raises(self):
        with self.assertRaises(ValueError):
            with frozen_gc():
                raise ValueError('boom')
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_leaves_an_application_freeze_alone(self):
        gc.freeze()
        before = gc.get_freeze_count()
        with frozen_gc():
            pass
        self.assertGreaterEqual(gc.get_freeze_count(), before)

    def test_garbage_made_inside_is_still_collected(self):
        class Node:
            pass

        with frozen_gc():
            a, b = Node(), Node()
            a.other, b.other = b, a
            del a, b
            self.assertGreaterEqual(gc.collect(), 2)


if __name__ == '__main__':
    unittest.main()
