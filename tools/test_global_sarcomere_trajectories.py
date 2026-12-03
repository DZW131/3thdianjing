import unittest

import numpy as np

from global_sarcomere_trajectories import (
    build_sequences,
    extract_tracks,
    skeleton_paths,
    split_z_contacts,
    texture_orientation,
)


class GlobalTrajectoryTests(unittest.TestCase):
    def test_texture_field_is_finite_and_shape_preserving(self):
        image = np.tile(np.arange(48, dtype=np.float32)[:, None] % 8, (1, 64))
        fields = texture_orientation(image, scales=(1.0, 2.0))
        self.assertEqual(len(fields), 2)
        for coherence, tangent in fields:
            self.assertEqual(coherence.shape, image.shape)
            self.assertEqual(tangent.shape, (*image.shape, 2))
            self.assertTrue(np.isfinite(coherence).all())
            self.assertTrue(np.isfinite(tangent).all())

    def test_skeleton_splits_at_branch_instead_of_routing_through_it(self):
        straight = np.zeros((15, 15), dtype=bool)
        straight[2:13, 7] = True
        paths, flags = skeleton_paths(straight)
        self.assertEqual(len(paths), 1)
        self.assertFalse(flags[0])

        branched = np.zeros((15, 15), dtype=bool)
        branched[7, 2:13] = True
        branched[2:8, 7] = True
        paths, flags = skeleton_paths(branched)
        self.assertGreaterEqual(len(paths), 3)
        self.assertTrue(any(flags))

    def test_crossing_z_boundaries_split_into_bundle_local_contacts(self):
        h, w = 72, 72
        region_prob = np.zeros((h, w), dtype=np.float32)
        region_prob[4:68, 15:21] = .95
        region_prob[4:68, 48:54] = .95
        coherence = np.ones((h, w), dtype=np.float32)
        tangent = np.zeros((h, w, 2), dtype=np.float32)
        tangent[..., 0] = 1.0
        labels, tracks = extract_tracks(region_prob, [(coherence, tangent)],
                                        threshold=.5, min_area=20)
        self.assertEqual(len(tracks), 2)

        z_mask = np.zeros((h, w), dtype=bool)
        z_mask[20, 10:60] = True
        z_mask[42, 10:60] = True
        _, contacts = split_z_contacts(z_mask, labels, region_prob, tracks,
                                       scale=1.0, max_probe_grid=3)
        sequences, edges, audit = build_sequences(contacts)

        self.assertEqual(len(sequences), 2)
        self.assertEqual(len(edges), 2)
        self.assertEqual({edge['track_id'] for edge in edges},
                         {track['track_id'] for track in tracks})
        self.assertTrue(all(edge['z1'] != edge['z2'] for edge in edges))
        self.assertTrue(all(edge['status'] == 'candidate_requires_anatomical_review'
                            for edge in edges))
        self.assertEqual(len(audit), 2)

    def test_low_confidence_contact_blocks_connection(self):
        contacts = [
            dict(track_id=1, parent_z=1, side=-1, arclength_grid_px=5.0,
                 contact_row_native=5.0, contact_col_native=2.0,
                 heuristic_confidence=.9, status='contact_candidate'),
            dict(track_id=1, parent_z=2, side=1, arclength_grid_px=12.0,
                 contact_row_native=12.0, contact_col_native=2.0,
                 heuristic_confidence=.4, status='abstain_low_confidence'),
            dict(track_id=1, parent_z=3, side=-1, arclength_grid_px=20.0,
                 contact_row_native=20.0, contact_col_native=2.0,
                 heuristic_confidence=.9, status='contact_candidate'),
        ]
        _, edges, audit = build_sequences(contacts)
        self.assertEqual(edges, [])
        self.assertEqual(len(audit), 2)
        self.assertTrue(all(row['status'] == 'abstained' for row in audit))


if __name__ == '__main__':
    unittest.main()
