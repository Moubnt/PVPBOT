"""The runner may wrap a full animation cycle one tick before braking."""
import numpy as np
from unittest.mock import patch
from pvpbot2.ground30 import ReachAdapter, StrideAdapter, initiative_contract, stride_contract


def test_immutable_prior_contracts():
    assert initiative_contract()['source']=='4bc086337fb1c6acb66921f39eb87e5b617c5d388c9733d45f8885b58d33af7f'
    assert stride_contract()['version']=='mirror_ground30_v11'


def test_sprint_wrap_preserves_history_without_overriding_entries():
    ad=object.__new__(StrideAdapter)
    ad.pending_index=0
    ad.start_data=1
    ad.first_light_token=17
    ad.cfg={'entry':.745,'carry':.987}
    ad.tail=1
    x=np.zeros((5,16))
    x[:,0]=np.arange(5)
    x[:,-2:]=[(1,1),(0,0),(1,0),(1,1),(1,1)]
    original=x.copy()
    parent=[('neutral',0.,0.,0.,0.,0.,1.,n,0.) for n in (.987,.745,.987,0.,.745)]
    def prior(self, a):
        return [parent[int(t[0])] for t in a]
    with patch.object(ReachAdapter,'_scenes',new=prior):
        result=ad._scenes(x)
        assert [row[7] for row in result]==[.987,.987,.745,0.,.745]
        assert [ad._scenes(t[None])[0] for t in x]==result
    assert np.array_equal(x,original)
