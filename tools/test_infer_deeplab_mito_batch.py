import unittest
import numpy as np
from infer_deeplab_mito_batch import overlay,PALETTE


class OverlayTest(unittest.TestCase):
    def test_semantic_color_and_background(self):
        mask=np.zeros((6,6),dtype=np.uint8);mask[2:4,2:4]=2
        image=np.full((6,6,3),90,dtype=np.uint8)
        result=overlay(image,mask)
        np.testing.assert_array_equal(result[2,2],PALETTE[2])
        np.testing.assert_array_equal(result[0,0],image[0,0])

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):overlay(np.zeros((2,2,3),dtype=np.uint8),np.full((2,2),9))


if __name__=='__main__':unittest.main()
