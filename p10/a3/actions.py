"""Full within-position panel. The controller receives observations, never a seed."""
from p10.a2.actions import Action as Original, EXTRA
from p10.pulses import TESTS
from p10.repair.stages import Probe as Earlier

BASE=('guide','repeat')+TESTS+EXTRA
# This mapping names the fixed probes. Order for confirmation is frozen separately.
MODES={'press':{'early':'guard','pose':'turn','track':'tangent'},
       'close_drawer':{'early':'brake','pose':'center','track':'follow'}}
NAMES={'early':'提前减速','pose':'提前减速与姿态调整','track':'提前减速与速度反馈',
       'regulate':'短程调速','sustain':'持续调速','return':'分段恢复'}
VERSION='a3'
class Probe(Earlier):
    def __init__(self,t,tag,version):
        assert t in MODES and version==VERSION
        assert tag in BASE or tag in MODES[t]
        self.label=tag
        if tag in BASE:
            # Every old alternative retains its A2 trigger and activation window.
            # The outer fork controls camera synchronisation only. Do not allow a
            # dormant pulse to start as soon as the new observer is ready.
            super().__init__(t,tag if tag in ('guide','repeat') else 'sustain','diag2')
            self.maximum=994 # let the inner A2 window run to its own end
            self.legacy=Original(t,tag,'a2')
        else:
            super().__init__(t,MODES[t][tag],'diag2')

    def step(self,*args):
        output=super().step(*args)
        if self.label in BASE:
            row=self.legacy.rows[-1]
            assert self.legacy.start<0 or self.start>=0 and self.start<=self.legacy.start
            # The four A2 pulses run to the end of their exact 4/12-step
            # window. Other A2 drawer probes yield immediately at crossing.
            if self.label in TESTS and self.passed:
                self.rows[-1][8:32]=row[8:32]
                output=output.new_tensor(row[8:16])
            # Preserve the actual pulse direction and sign separately
            # from column 37, which marks the shared camera fork.
            self.rows[-1][32:37]=row[32:37]
            assert row[8:16]==output.tolist()
        return output
