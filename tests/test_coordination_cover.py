"""CoVer-Nav development round 5: negative-evidence frontier value and the no-early-stop rule (coordination.py)."""

import unittest

from microduck_qwen import coordination as C
from microduck_qwen.mapping import FREE, OCCUPIED, OccupancyMap


def corridor_map():
    """Known free strip y in [-0.5, 0.5], x in [-2, 0]; a mapped wall at x = 1; everything else unknown."""
    m = OccupancyMap(size_m=10.0)
    for x in [i * 0.1 - 2.0 for i in range(21)]:
        for y in [j * 0.1 - 0.5 for j in range(11)]:
            m.grid[m.index(x, y)] = FREE
    m.grid[int(m.index(1.05, 0.0)[0]), :] = OCCUPIED   # by cell index: a float y loop leaves rounding holes
    return m


class UnseenCellsTest(unittest.TestCase):
    def test_counts_unknown_only_and_stops_at_known_walls(self):
        m = corridor_map()
        cells = C.unseen_cells(m, (0.5, 0.0), 1.8)
        self.assertTrue(cells)
        for flat in cells:
            i, j = divmod(flat, m.n)
            self.assertEqual(m.grid[i, j], 0)
            x, _ = m.center(i, j)
            self.assertLess(x, 1.05, "cells behind the mapped wall are hidden")

    def test_known_area_gives_nothing(self):
        m = OccupancyMap(size_m=4.0)
        m.grid[:] = FREE
        self.assertEqual(C.unseen_cells(m, (0.0, 0.0), 1.8), set())


class KeepSearchingTest(unittest.TestCase):
    def test_only_cover_nav_keeps_searching_and_only_a_few_times(self):
        m = corridor_map()
        self.assertFalse(C.Coordinator(2).keep_searching(0, m))
        self.assertFalse(C.CostUtility(2).keep_searching(0, m))
        team = C.CoVerNav(2)
        team.PERSIST = True   # off by default since round 6
        answers = [team.keep_searching(0, m) for _ in range(team.PERSIST_MAX + 1)]
        self.assertEqual(answers, [True] * team.PERSIST_MAX + [False])
        team.duck_ended(1, {})
        self.assertFalse(team.keep_searching(1, m), "a duck whose episode ended is not kept")

    def test_no_frontier_left_ends_the_search(self):
        m = OccupancyMap(size_m=4.0)
        m.grid[:] = FREE
        team = C.CoVerNav(2)
        team.PERSIST = True
        self.assertFalse(team.keep_searching(0, m))

    def test_off_by_default(self):
        self.assertFalse(C.CoVerNav(2).keep_searching(0, corridor_map()))


if __name__ == "__main__":
    unittest.main()
