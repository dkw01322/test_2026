import unittest
import torch
from src.image_geometry import resize_detection,restore_boxes,normalized_cxcywh,crop_detection,resize_intrinsics


class ImageGeometryTests(unittest.TestCase):
    def test_letterbox_roundtrip_with_rounding(self):
        x=torch.rand(3,31,53); boxes=torch.tensor([[1.,2.,52.,30.]])
        y,b,t=resize_detection(x,boxes,(64,64))
        self.assertEqual(y.shape,(3,64,64))
        torch.testing.assert_close(restore_boxes(b,t),boxes)
        self.assertNotEqual(t.scale_xy[0],t.scale_xy[1])

    def test_stretch_normalized_boxes_unchanged(self):
        x=torch.rand(3,20,40); b=torch.tensor([[4.,5.,32.,18.]])
        _,bb,t=resize_detection(x,b,(30,30),'stretch')
        torch.testing.assert_close(normalized_cxcywh(b,(20,40)),normalized_cxcywh(bb,(30,30)))

    def test_crop_keeps_labels_and_fraction(self):
        x=torch.rand(3,20,20)
        boxes=torch.tensor([[1.,1.,5.,5.],[10.,10.,18.,18.],[4.,4.,12.,12.]])
        image,b,labels,keep=crop_detection(x,boxes,torch.tensor([3,7,9]),(0,0,10,10),.5)
        self.assertEqual(labels.tolist(),[3,9]);self.assertEqual(keep.tolist(),[True,False,True])
        torch.testing.assert_close(b[1],torch.tensor([4.,4.,10.,10.]))
        self.assertEqual(image.shape,(3,10,10))

    def test_intrinsics_and_pixel_center_transform(self):
        K=torch.tensor([[20.,0.,9.5],[0.,20.,9.5],[0.,0.,1.]])
        _,_,t=resize_detection(torch.rand(3,20,20),torch.empty(0,4),(40,60))
        p=torch.tensor([.2,.1,1.]);old=K@p;new=resize_intrinsics(K,t)@p
        sx,sy=t.scale_xy
        expected=torch.tensor([(old[0]+.5)*sx-.5+t.left,(old[1]+.5)*sy-.5+t.top,1.])
        torch.testing.assert_close(new,expected)

    def test_empty_boxes_and_range_guard(self):
        out,b,t=resize_detection(torch.rand(3,20,30),torch.empty(0,4),(32,32))
        self.assertEqual(b.shape,(0,4));self.assertEqual(restore_boxes(b,t).shape,(0,4))
        with self.assertRaises(ValueError):
            resize_detection(torch.rand(3,20,30),torch.tensor([[-1.,0.,8.,8.]]),(32,32))


if __name__=='__main__':unittest.main()
