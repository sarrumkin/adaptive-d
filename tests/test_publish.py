"""Rendering uses the calibration winner and the same AR reference for every family."""
import unittest
from xml.etree import ElementTree

from evaluation.publish import chart, name, TASKS


class PublishTest(unittest.TestCase):
    def test_selects_fixed_once_across_tasks(self):
        families = {key: {"fr32": dict(versus_ar=.99),
                          "round": dict(versus_ar=.6 + i/2),
                          "python": dict(versus_ar=1.5)}
                    for i, (key, _) in enumerate(TASKS)}
        source = chart(dict(selected=dict(fixed="fr32"), test=dict(families=families)))
        root = ElementTree.fromstring(source)
        labels = [node.text for node in root.iter("{http://www.w3.org/2000/svg}text")]
        self.assertEqual(labels.count("0.990×"), 4)
        self.assertIn("Fixed (FR32)", labels)
        self.assertIn("0.600×", labels)
        self.assertIn("2.100×", labels)
        self.assertIn("AR (1×)", labels)

    def test_external_settings_are_in_the_row_names(self):
        self.assertEqual(name("ngram-2-4"), "n-gram (2, 4)")
        self.assertEqual(name("eagle3-5"), "EAGLE-3 K5")
        self.assertEqual(name("dflash2-3"), "DFlash2 K3")
        self.assertEqual(name("dspark-4"), "DSpark K4")
