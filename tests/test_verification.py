"""Exercise the actual C++ length selector without a model or the server."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class VerificationTest(unittest.TestCase):
    def test_survival_projection_and_remaining_budget(self):
        include = Path(__file__).resolve().parents[1] / "src/verification"
        source = """
#include "verification.h"
#include <iostream>
int main() {
    const double high[] = {1, 1, 1, 1};
    const double low[] = {0, 0, 0, 0};
    const double rising[] = {0, 0, 0, 0.4};
    const double medium[] = {0.8, 0.7, 0.3, 0.1};
    for (auto p : {high, low, rising, medium}) {
        std::cout << verification_length(p, 0, 4) << ' ';
    }
    std::cout << verification_length(high, 4, 2);
}
"""
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "check"
            subprocess.run(["c++", "-std=c++17", "-I", include, "-x", "c++", "-", "-o", exe],
                           input=source, text=True, check=True)
            self.assertEqual(subprocess.check_output([exe], text=True), "4 1 2 2 2")
