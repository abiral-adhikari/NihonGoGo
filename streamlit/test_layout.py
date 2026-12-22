import unittest
from PIL import Image
from layout import paint, regions


class PanelTest(unittest.TestCase):
    def test_bounds_and_nested_detections(self):
        outer = ([(-2, 1), (40, 0), (42, 39), (0, 40)], "", .9)
        inner = ([(4, 4), (12, 4), (12, 15), (4, 15)], "", .8)
        self.assertEqual(regions([outer, inner, outer], (40, 40)), [(0, 0, 40, 40)])
        self.assertEqual(regions([], (40, 40)), [])

    def test_paint_stays_in_box(self):
        image = Image.new("RGB", (100, 100), "red")
        paint(image, (0, 0, 80, 60), "Hello")
        self.assertEqual(image.getpixel((79, 59)), (255, 255, 255))
        self.assertEqual(image.getpixel((80, 60)), (255, 0, 0))
        paint(image, (90, 90, 96, 96), "Too long to fit")
        self.assertEqual(image.getpixel((90, 90)), (255, 0, 0))
