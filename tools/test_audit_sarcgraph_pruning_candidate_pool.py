import unittest

from audit_sarcgraph_pruning_candidate_pool import summarize


class SarcGraphCandidatePoolAuditTests(unittest.TestCase):
    def test_separates_upstream_selected_edges_from_supported_alternatives(self):
        rows = [
            dict(case='a', selected_by_upstream='true',
                 geometry_flag='Z_axis_not_transverse_to_link',
                 direction_flag='weak_or_conflicting', period_status='local_spacing_outlier'),
            dict(case='a', selected_by_upstream='false',
                 geometry_flag='Z_contact_geometry_consistent',
                 direction_flag='supported', period_status='locally_consistent'),
        ]
        summary, per_case, _ = summarize(rows)
        self.assertEqual(summary['upstream_selected']['count'], 1)
        self.assertEqual(summary['upstream_rejected']['all_three'], 1)
        self.assertEqual(per_case[0]['supported_alternatives'], 1)


if __name__ == '__main__':
    unittest.main()
