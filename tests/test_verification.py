"""Exercise the actual C++ length selector without a model or the server."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class VerificationTest(unittest.TestCase):
    def test_fixed_widths_and_remaining_budget(self):
        include = Path(__file__).resolve().parents[1] / "src/verification"
        source = """
#include "verification.h"
#include <iostream>
int main() {
    const char *modes[] = {nullptr, "l4", "l2"};
    for (auto mode : modes) {
        const FixedVerification policy(mode);
        for (int remaining : {1, 2, 3, 4, 10}) {
            std::cout << policy.length(remaining) << ' ';
        }
    }
    try {
        FixedVerification invalid("l3");
        return 1;
    } catch (const std::invalid_argument &) {
        return 0;
    }
}
"""
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "check"
            subprocess.run(["c++", "-std=c++17", "-I", include, "-x", "c++", "-", "-o", exe],
                           input=source, text=True, check=True)
            actual = subprocess.check_output([exe], text=True)
            self.assertEqual(actual.split(), "1 2 3 4 4 1 2 3 4 4 1 2 2 2 2".split())
