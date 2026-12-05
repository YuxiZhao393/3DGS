"""Full-frame square matching through the unchanged official MASt3R loader."""
from unittest.mock import patch

from ..brpo_consistency import mast3r as original


_geometry=original.preprocessing_geometry


def geometry(original_size,image_size=512):
    # Keep a stable function reference while the parent's global is patched.
    result=_geometry(original_size,image_size)
    rw,rh=result['resized_size']
    if rw==rh:
        halfw=(2*(rw//2))//16*8;halfh=(2*(rh//2))//16*8
        result.update(crop_offset=[rw//2-halfw,rh//2-halfh],output_size=[2*halfw,2*halfh])
    return result


class FullFrameMatcher(original.MASt3RMatcher):
    def match(self,generated,real,reference_name):
        loader=self.loader
        def full_loader(paths,**kwargs):
            return loader(paths,**dict(kwargs,square_ok=True))
        with patch.object(original,'preprocessing_geometry',geometry),patch.object(self,'loader',full_loader):
            result=super().match(generated,real,reference_name)
        self.last_metadata['square_ok']=True
        return result
