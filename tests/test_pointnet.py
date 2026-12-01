"""PointNet의 순서·패딩·T-Net·라벨·학습 계약을 검사한다."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from src.pointnet import (TinyPointNet, TransformNet, normalize_points, masked_max,
    orthogonal_regularizer, pointnet_loss, point_collate, augment_points,
    PointFileDataset, ToyPointClouds, fit, load_model, predict,
    segmentation_confusion, mean_iou, run_epoch)


class PointNetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_classification_invariant_and_segmentation_equivariant(self):
        model = TinyPointNet().eval()
        points = torch.randn(2,11,3)
        valid = torch.ones(2,11,dtype=torch.bool)
        perm = torch.randperm(11)
        a,b = model(points,valid),model(points[:,perm],valid[:,perm])
        torch.testing.assert_close(a['class_logits'],b['class_logits'],atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(a['point_logits'][:,perm],b['point_logits'],atol=2e-6,rtol=1e-5)

    def test_padding_is_invisible_even_when_nan(self):
        model = TinyPointNet().eval()
        points = torch.randn(2,9,3)
        padded = torch.cat((points,torch.full((2,5,3),float('nan'))),dim=1)
        valid = torch.arange(14)[None].expand(2,-1) < 9
        a,b = model(points),model(padded,valid)
        torch.testing.assert_close(a['class_logits'],b['class_logits'])
        torch.testing.assert_close(a['point_logits'],b['point_logits'][:,:9])
        self.assertEqual(float(b['point_logits'][:,9:].abs().sum()),0)

    def test_masked_max_does_not_let_zero_beat_negative_features(self):
        values=torch.tensor([[[-3.,-5.],[-2.,-4.],[0.,0.]]])
        mask=torch.tensor([[True,True,False]])
        torch.testing.assert_close(masked_max(values,mask),torch.tensor([[-2.,-4.]]))

    def test_normalization_translation_scale_padding_and_degenerate(self):
        points=torch.randn(2,8,3)
        valid=torch.ones(2,8,dtype=torch.bool)
        a=normalize_points(points,valid)
        b=normalize_points(points*3+torch.tensor([10.,-5.,2.]),valid)
        torch.testing.assert_close(a,b,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(a.mean(1),torch.zeros(2,3),atol=1e-6,rtol=0)
        self.assertTrue(torch.isfinite(normalize_points(torch.ones(1,3,3),torch.ones(1,3,dtype=torch.bool))).all())
        with self.assertRaises(ValueError):
            normalize_points(points,torch.zeros_like(valid))

    def test_tnet_identity_and_orthogonal_penalty(self):
        tnet=TransformNet(3)
        transform=tnet(torch.randn(2,9,3),torch.ones(2,9,dtype=torch.bool))
        torch.testing.assert_close(transform,torch.eye(3)[None].expand(2,-1,-1))
        self.assertEqual(float(orthogonal_regularizer(transform)),0)
        self.assertGreater(float(orthogonal_regularizer(transform*2)),0)
        orthogonal_regularizer(transform*2).backward()
        self.assertGreater(float(tnet.final.bias.grad.abs().sum()),0)

    def test_loss_masks_labels_and_backpropagates(self):
        model=TinyPointNet()
        points,valid,cls,parts=point_collate([ToyPointClouds()[0],ToyPointClouds()[1]])
        out=model(points,valid)
        loss=pointnet_loss(out,cls,parts,valid)
        changed=parts.clone();changed[~valid]=999999
        torch.testing.assert_close(loss,pointnet_loss(out,cls,changed,valid))
        loss.backward()
        for module in (model.classifier,model.segmenter,model.input_tnet.final,model.feature_tnet.final):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_augmentation_keeps_point_label_correspondence(self):
        points=torch.arange(30).reshape(10,3).float()
        labels=torch.arange(10)
        p,y=augment_points(points,labels,jitter_std=0,generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(p,points[y])

    def test_miou_aggregates_valid_points_only(self):
        prediction=torch.tensor([[0,0,1,1,2]])
        target=torch.tensor([[0,1,1,-100,2]])
        mask=torch.tensor([[True,True,True,True,False]])
        confusion=segmentation_confusion(prediction,target,mask,3)
        torch.testing.assert_close(confusion,torch.tensor([[1,0,0],[1,1,0],[0,0,0]]))
        self.assertAlmostEqual(mean_iou(confusion),.5)

    def test_unselected_task_labels_do_not_affect_metrics(self):
        model=TinyPointNet(classes=4,parts=2,input_tnet=False,feature_tnet=False)
        sample=(torch.randn(5,3),1,torch.arange(5))
        # part 라벨 2~4는 이 head 범위를 벗어나지만 분류 태스크에는 무관하다.
        metrics=run_epoch(model,[point_collate([sample])],task='classification')
        self.assertTrue(np.isfinite(metrics['loss']))
        self.assertTrue(np.isnan(metrics['point_acc']))
        # 반대로 segmentation에서는 사용하지 않는 class_id 범위를 검사하지 않는다.
        sample=(torch.randn(5,3),999,torch.arange(5)%2)
        metrics=run_epoch(model,[point_collate([sample])],task='segmentation')
        self.assertTrue(np.isfinite(metrics['loss']))
        self.assertTrue(np.isnan(metrics['class_acc']))

    def test_npz_npy_and_invalid_label_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            points=np.random.default_rng(7).normal(size=(7,3)).astype('float32')
            labels=np.arange(7,dtype='int64')%2
            np.savez(root/'a.npz',points=points,class_id=np.int64(1),point_labels=labels)
            np.save(root/'b.npy',points)
            np.savez(root/'b.labels.npz',class_id=np.int64(2),point_labels=labels)
            ds=PointFileDataset(root)
            self.assertEqual(len(ds),2)
            a,b=ds[0],ds[1]
            torch.testing.assert_close(a[0],b[0]);self.assertEqual((a[1],b[1]),(1,2))
            np.savez(root/'a.npz',points=points,class_id=np.float32(1.2),point_labels=labels)
            with self.assertRaises(ValueError):
                ds[0]

    def test_train_checkpoint_and_variable_length_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'best.pt'
            train,val=ToyPointClouds(32,100),ToyPointClouds(12,900)
            model,history=fit(train,val,epochs=4,batch_size=8,checkpoint=path,
                              config=dict(input_tnet=False,feature_tnet=False))
            self.assertLess(history[-1]['train']['loss'],history[0]['train']['loss'])
            self.assertFalse(model.training)
            state=torch.load(path,weights_only=True)
            self.assertEqual(state['val']['loss'],min(x['val']['loss'] for x in history))
            clouds=[val[0][0],val[1][0]]
            a,b=predict(model,clouds),predict(load_model(path),clouds)
            torch.testing.assert_close(a[0],b[0])
            for x,y,cloud in zip(a[1],b[1],clouds):
                torch.testing.assert_close(x,y);self.assertEqual(len(x),len(cloud))


if __name__=='__main__':
    unittest.main()
