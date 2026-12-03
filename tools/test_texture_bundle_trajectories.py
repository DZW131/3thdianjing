import unittest

import numpy as np

from texture_bundle_trajectories import (
    consensus_tangent,
    localize_z_contacts,
    order_contacts,
    trace_texture_tracks,
)


class TextureTrajectoryTests(unittest.TestCase):
    def test_multiscale_consensus_respects_unoriented_tangents(self):
        coherence = np.ones((32, 32), np.float32)
        vertical = np.zeros((32, 32, 2), np.float32)
        vertical[..., 0] = 1
        reversed_vertical = -vertical
        tangent, quality, agreement = consensus_tangent([
            (coherence, vertical), (coherence, reversed_vertical)])
        self.assertGreater(float(agreement.mean()), .99)
        self.assertGreater(float(quality.mean()), .99)
        self.assertGreater(float(np.abs(tangent[..., 0]).mean()), .99)

    def test_confident_parallel_field_yields_long_separate_tracks(self):
        h, w = 128, 128
        coherence = np.ones((h, w), np.float32)
        tangent = np.zeros((h, w, 2), np.float32)
        tangent[..., 0] = 1
        result = trace_texture_tracks([(coherence, tangent)], seed_spacing=24,
                                      quality_threshold=.5, min_length=80,
                                      duplicate_distance=4)
        tracks = result[-1]
        self.assertGreaterEqual(len(tracks), 3)
        self.assertTrue(all(track['path_length_grid_px'] >= 80 for track in tracks))
        means = [track['points_rc'][:, 1].mean() for track in tracks]
        self.assertGreaterEqual(len(set(round(x) for x in means)), 3)

    def test_low_quality_field_abstains(self):
        coherence = np.full((64, 64), .1, np.float32)
        tangent = np.zeros((64, 64, 2), np.float32)
        tangent[..., 1] = 1
        tracks = trace_texture_tracks([(coherence, tangent)], seed_spacing=8,
                                      quality_threshold=.3, min_length=20)[-1]
        self.assertEqual(tracks, [])

    def test_z_boundary_splits_to_two_tracks_without_cross_bundle_edge(self):
        h, w = 64, 72
        quality = np.ones((h, w), np.float32)
        tracks = []
        for track_id, col in [(1, 20), (2, 48)]:
            points = np.stack([np.arange(8, 56), np.full(48, col)], axis=1).astype(np.float32)
            arclength = np.arange(len(points), dtype=np.float32)
            tangent = np.tile(np.array([[1.0, 0.0]], np.float32), (len(points), 1))
            tracks.append(dict(track_id=track_id, points_rc=points,
                               arclength=arclength, tangents=tangent,
                               path_length_grid_px=47., mean_field_quality=.9))
        z = np.zeros((h, w), bool)
        z[30, 14:55] = True
        _, contacts = localize_z_contacts(z, tracks, quality, scale=1.0,
                                          max_distance=3, quality_threshold=.5)
        self.assertEqual({row['track_id'] for row in contacts}, {1, 2})
        sequences, edges, audit = order_contacts(contacts)
        self.assertEqual(len(sequences), 2)
        self.assertEqual(edges, [])
        self.assertEqual(audit, [])

    def test_uncertain_intermediate_contact_blocks_sequence(self):
        contacts = [
            dict(track_id=1, parent_z=1, arclength_grid_px=2., local_quality=.9,
                 status='contact_candidate', contact_row_grid=2., contact_col_grid=1.),
            dict(track_id=1, parent_z=2, arclength_grid_px=8., local_quality=.1,
                 status='abstain_low_field_quality', contact_row_grid=8., contact_col_grid=1.),
            dict(track_id=1, parent_z=3, arclength_grid_px=15., local_quality=.9,
                 status='contact_candidate', contact_row_grid=15., contact_col_grid=1.),
        ]
        _, edges, audit = order_contacts(contacts)
        self.assertEqual(edges, [])
        self.assertEqual(len(audit), 2)
        self.assertTrue(all(row['status'] == 'abstained' for row in audit))


if __name__ == '__main__':
    unittest.main()
