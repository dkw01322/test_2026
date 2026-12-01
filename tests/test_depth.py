"""깊이의 값/위치/마스크 및 teacher/student 학습 경로 검증."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from src import depth_anything_toy as d


class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):torch.manual_seed(4)

    def test_scale_shift_recovers_affine(self):
        pred=torch.arange(24,dtype=torch.float32).reshape(2,1,3,4).requires_grad_()
        target=2.5*pred.detach()+3
        valid=torch.ones_like(pred,dtype=torch.bool);valid[:,:,:,0]=False
        aligned,a,b=d.scale_shift_align(pred,target,valid)
        torch.testing.assert_close(a,torch.full_like(a,2.5))
        torch.testing.assert_close(b,torch.full_like(b,3))
        torch.testing.assert_close(aligned[valid],target[valid])
        d.depth_loss(pred,target,valid,"scale_shift").backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_singular_and_empty_alignment_are_safe(self):
        pred=torch.full((2,1,2,3),4.,requires_grad=True)
        target=torch.full_like(pred,9.)
        valid=torch.ones_like(pred,dtype=torch.bool);valid[1]=False
        aligned,a,b=d.scale_shift_align(pred,target,valid)
        self.assertEqual(a[:,0,0,0].tolist(),[1.,1.])
        self.assertEqual(b[:,0,0,0].tolist(),[5.,0.])
        self.assertTrue((aligned[0]==9).all());self.assertTrue((aligned[1]==0).all())
        d.masked_l1(aligned,target,valid).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_median_affine_invariance_positive_only(self):
        p=torch.tensor([[[[1.,2.,3.],[4.,5.,8.]]]])
        mask=torch.ones_like(p,dtype=torch.bool)
        self.assertLess(float(d.affine_invariant_l1(p,3*p+4,mask)),1e-6)
        self.assertGreater(float(d.affine_invariant_l1(p,-p+10,mask)),1.)

    def test_invalid_nan_and_all_invalid_gradients(self):
        for kind in ("metric","median","scale_shift"):
            pred=torch.tensor([[[[1.,float("nan")],[3.,4.]]]],requires_grad=True)
            target=torch.tensor([[[[2.,float("nan")],[4.,5.]]]])
            valid=torch.tensor([[[[True,False],[True,True]]]])
            loss=d.depth_loss(pred,target,valid,kind);loss.backward()
            self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(pred.grad).all())
            self.assertEqual(float(pred.grad[0,0,0,1]),0.)
            empty=torch.zeros_like(valid)
            new_pred=pred.detach().clone().requires_grad_()
            zero=d.depth_loss(new_pred,target,empty,kind)
            self.assertEqual(float(zero),0.);zero.backward()
            self.assertTrue(torch.isfinite(new_pred.grad).all())

    def test_gradient_ignores_invalid_boundary(self):
        p=torch.tensor([[[[1.,999.,4.]]]])
        t=torch.tensor([[[[1.,float("nan"),4.]]]])
        valid=torch.tensor([[[[True,False,True]]]])
        self.assertEqual(float(d.gradient_loss(p,t,valid)),0.)

    def test_paired_flip_and_disparity_order(self):
        x=torch.arange(18).reshape(3,2,3)
        target=torch.arange(6).reshape(1,2,3).float()+1
        mask=target>2
        xf,tf,mf=d.paired_horizontal_flip(x,target,mask)
        torch.testing.assert_close(xf.flip(-1),x);torch.testing.assert_close(tf.flip(-1),target)
        self.assertTrue(torch.equal(mf.flip(-1),mask))
        a=d.ToyDepthDataset(1,seed=42,representation="depth")[0]
        b=d.ToyDepthDataset(1,seed=42,representation="disparity")[0]
        torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(a[1].reciprocal(),b[1])

    def test_cutmix_keeps_independent_region_alignment(self):
        target=torch.arange(16,dtype=torch.float32).reshape(1,1,4,4)+1
        pred=2*target+3
        mask=torch.zeros_like(target,dtype=torch.bool);mask[...,:2,:]=True
        other=torch.flip(target,[-1])+10
        mixed=torch.where(mask,pred,4*other-5)
        loss=d.cutmix_relative_loss(mixed,target,other,mask,~mask)
        self.assertLess(float(loss),1e-6)
        images=torch.cat([torch.zeros(1,3,4,4),torch.ones(1,3,4,4)])
        pseudos=torch.cat([target,other]);valid=torch.ones_like(pseudos,dtype=torch.bool)
        x,ta,tb,ma,mb=d.cutmix_unlabeled(images,pseudos,valid,torch.tensor([1,0]))
        self.assertTrue(torch.equal(ma|mb,valid));self.assertFalse((ma&mb).any())
        torch.testing.assert_close(tb,pseudos.flip(0));self.assertEqual(float(x[0,0,0,0]),1.)

    def test_feature_loss_detaches_teacher_and_margin(self):
        s=torch.randn(2,4,3,3,requires_grad=True)
        t=torch.randn_like(s,requires_grad=True)
        loss=d.feature_cosine_loss(s,t,margin=.9);loss.backward()
        self.assertGreater(float(s.grad.abs().sum()),0.);self.assertIsNone(t.grad)
        self.assertAlmostEqual(float(d.feature_cosine_loss(s.detach(),s.detach(),margin=.9)),0.,places=6)

    def test_npy_dataset_preserves_units_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"images").mkdir();(root/"depths").mkdir()
            Image.new("RGB",(6,4),(128,64,32)).save(root/"images/a.png")
            arr=np.full((4,6),2000.,dtype=np.float32);arr[0,0]=np.nan;arr[1,1]=0
            np.save(root/"depths/a.npy",arr)
            x,y,m=d.DepthNpyDataset(root,size=(4,6))[0]
            self.assertEqual(tuple(x.shape),(3,4,6));self.assertEqual(float(y[m].mean()),2000.)
            self.assertFalse(bool(m[0,0,0]));self.assertFalse(bool(m[0,1,1]));self.assertTrue(torch.isfinite(y).all())
            _,inverse,valid=d.DepthNpyDataset(root,size=(4,6),representation="disparity")[0]
            torch.testing.assert_close(inverse[valid],torch.full_like(inverse[valid],.0005))

    def test_odd_shape_finite_gradient(self):
        model=d.TinyDepthNet(width=4)
        pred=model(torch.rand(2,3,19,27))
        self.assertEqual(tuple(pred.shape),(2,1,19,27));self.assertTrue((pred>0).all())
        pred.mean().backward();self.assertGreater(float(model.enc3[0].weight.grad.abs().sum()),0.)

    def test_supervised_and_student_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            train=DataLoader(d.ToyDepthDataset(8,size=16,seed=10),batch_size=4)
            val=DataLoader(d.ToyDepthDataset(4,size=16,seed=90),batch_size=4)
            unlabeled=DataLoader(d.ToyDepthDataset(8,size=16,seed=190),batch_size=4)
            teacher,hist=d.fit_depth(d.TinyDepthNet(width=4),train,val,epochs=2,checkpoint=Path(tmp)/"teacher.pt")
            before={k:v.clone() for k,v in teacher.state_dict().items()}
            student,history=d.fit_depth(d.TinyDepthNet(width=4),train,val,epochs=2,
                teacher=teacher,unlabeled_loader=unlabeled,use_cutmix=True,feature_weight=.01,
                checkpoint=Path(tmp)/"student.pt")
            restored,state=d.load_depth_model(Path(tmp)/"student.pt")
            self.assertFalse(student.training);self.assertFalse(teacher.training)
            self.assertEqual(state["val_loss"],min(v["val_loss"] for v in history))
            x=next(iter(val))[0];torch.testing.assert_close(student(x),restored(x))
            for k,v in teacher.state_dict().items():torch.testing.assert_close(v,before[k])
            self.assertTrue(all(p.grad is None or not p.requires_grad for p in teacher.parameters()))

    def test_rgb_only_student_batch_and_gradient(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rgb=root/"unlabeled";rgb.mkdir()
            for i in range(5):
                Image.new("RGB",(19,13),(60+i*20,100,130)).save(rgb/f"{i}.png")
            dataset=d.RGBOnlyDataset(rgb,size=(16,16))
            loader=DataLoader(dataset,batch_size=3)
            batch=next(iter(loader))
            self.assertEqual(tuple(batch.shape),(3,3,16,16))
            self.assertIs(d.extract_unlabeled_images(batch),batch)
            self.assertIs(d.extract_unlabeled_images((batch,None)),batch)
            self.assertIs(d.extract_unlabeled_images({"images":batch}),batch)
            with self.assertRaises(ValueError):d.extract_unlabeled_images(batch[0])
            train=DataLoader(d.ToyDepthDataset(6,size=16,seed=5),batch_size=3)
            val=DataLoader(d.ToyDepthDataset(3,size=16,seed=80),batch_size=3)
            teacher=d.TinyDepthNet(width=4)
            teacher_state={k:v.clone() for k,v in teacher.state_dict().items()}
            student=d.TinyDepthNet(width=4);initial=student.head.weight.detach().clone()
            student,_=d.fit_depth(student,train,val,epochs=1,teacher=teacher,unlabeled_loader=loader,
                                  checkpoint=root/"student.pt")
            self.assertFalse(torch.equal(initial,student.head.weight))
            self.assertGreater(float(student.head.weight.grad.abs().sum()),0.)
            for k,v in teacher.state_dict().items():torch.testing.assert_close(v,teacher_state[k])
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in teacher.parameters()))


if __name__=="__main__":unittest.main()
