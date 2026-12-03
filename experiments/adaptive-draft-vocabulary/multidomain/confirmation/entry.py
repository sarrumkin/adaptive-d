"""Use the same measurement engine with the frozen quotation-aware classifier."""
from multidomain_benchmark import measure
from quoted import FinalRouter
def run(root,src,out):
    measure(root,src,out,extra_method="quoted",extra_factory=FinalRouter)
