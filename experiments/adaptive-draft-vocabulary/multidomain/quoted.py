"""Protect quoted target-language names while preserving apostrophes within real words."""
import re
from guarded import GuardedRouter
QUOTED = re.compile(r"‘[^’\n]*’|‹[^›\n]*›|„[^“\n]*“|(?<!\w)'[^'\n]+'(?!\w)")
class FinalRouter(GuardedRouter):
    def predict(self,prompt,method):
        if method=="quoted":
            return super().predict(QUOTED.sub(" ",prompt),"guarded")
        return super().predict(prompt,method)
