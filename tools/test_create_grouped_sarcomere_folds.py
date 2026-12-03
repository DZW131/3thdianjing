import unittest

from tools.create_grouped_sarcomere_folds import assign_grouped_folds


class GroupedFoldTests(unittest.TestCase):
    def test_groups_are_disjoint_and_samples_cover_once(self):
        ids = [f"case{i}__img{j}" for i in range(7) for j in range(i % 3 + 1)]
        result = assign_grouped_folds(ids, n_folds=5, seed=13)
        group_sets = [set(fold["group_ids"]) for fold in result["folds"]]
        for i in range(len(group_sets)):
            for j in range(i + 1, len(group_sets)):
                self.assertFalse(group_sets[i] & group_sets[j])
        observed = [sample for fold in result["folds"] for sample in fold["sample_ids"]]
        self.assertCountEqual(observed, ids)

    def test_requires_enough_groups(self):
        with self.assertRaises(ValueError):
            assign_grouped_folds(["only__one", "only__two"], n_folds=3)


if __name__ == "__main__":
    unittest.main()
