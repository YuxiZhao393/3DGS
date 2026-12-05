"""Documented compatibility fix for gsplat 1.5.3's opacity-reset predicate.

Upstream contains ``step % reset_every == 0 & step > 0``, a chained
comparison that is always false. Keep upstream densification/pruning and
repair only the documented periodic reset. No vendor/site-packages edits.
"""
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import reset_opa
import inspect
import gsplat


class ReconstructionStrategy(DefaultStrategy):
    def __init__(self, *args, **kwargs):
        if gsplat.__version__ != "1.5.3" or "step % self.reset_every == 0 & step > 0" not in inspect.getsource(DefaultStrategy.step_post_backward):
            raise RuntimeError("Opacity compatibility fix requires the audited gsplat 1.5.3 source")
        super().__init__(*args, **kwargs)

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        super().step_post_backward(params, optimizers, state, step, info, packed=packed)
        if 0 < step < self.refine_stop_iter and step % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state=state, value=self.prune_opa * 2.0)
