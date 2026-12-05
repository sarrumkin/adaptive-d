"""Use the same native one-slot engine with the positive capability check."""
from multidomain_benchmark import measure
from open_set import CapabilityRouter

def run(root, src, out):
    measure(root, src, out, extra_method="open", extra_factory=CapabilityRouter)
