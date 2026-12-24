"""MAIN model: trained on the pooled data of every registered sport. Used for any sport that has no model of its own."""
from core.base_model import BaseSportModel
from core.registry import REGISTRY, register


@register
class GenericModel(BaseSportModel):
    sport = "generic"

    def _subs(self):
        return [c() for s, c in REGISTRY.items() if s != "generic"]

    @property
    def person_aliases(self):
        out = {}
        for m in self._subs():
            out.update(m.person_aliases)
        return out

    def train_paths(self): return [p for m in self._subs() for p in m.train_paths()]
    def test_paths(self): return [p for m in self._subs() for p in m.test_paths()]
    def wearable_roots(self): return [p for m in self._subs() for p in m.wearable_roots()]
    def labels_files(self): return [p for m in self._subs() for p in m.labels_files()]
    def paired_paths(self): return [p for m in self._subs() for p in m.paired_paths()]
