"""VGGT 토이의 차원/좌표/게이지/마스크 계약을 독립적으로 검증한다."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from src.vggt_toy import (pixel_grid,transform_points,backproject_depth,project_points,
    cameras_to_first,normalize_geometry,rotation_6d_to_matrix,confidence_regression,
    AlternatingAttention,TinyVGGT,geometry_loss,PlaneScenes,GeometryNPZDataset,
    geometry_collate,train_model,load_model,predict,match_query_points,reprojection_loss)


class VGGTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7); torch.set_num_threads(1)

    def test_projection_backprojection_and_translation(self):
        depth=torch.full((1,2,3,4),2.)
        K=torch.tensor([[4.,0,1.5],[0,3.,1],[0,0,1.]]).expand(1,2,3,3).clone()
        cameras=torch.eye(4).expand(1,2,4,4).clone(); cameras[:,1,0,3]=.3
        camera_points=backproject_depth(depth,K)
        world=transform_points(camera_points,cameras)
        uv,valid=project_points(world,torch.linalg.inv(cameras),K,(3,4))
        torch.testing.assert_close(uv,pixel_grid(3,4)[None,None,:,:,:2].expand_as(uv))
        self.assertTrue(valid.all())
        target=pixel_grid(3,4)[None,None,:,:,:2].expand_as(uv)
        self.assertLess(float(reprojection_loss(world,cameras,K,target,valid,(3,4))),1e-6)
        behind=world.clone(); behind[...,2]=-1
        _,valid=project_points(behind,torch.linalg.inv(cameras),K,(3,4))
        self.assertFalse(valid.any())

    def test_first_camera_gauge_and_scene_scale(self):
        c=torch.eye(4).expand(1,2,4,4).clone(); c[:,:,0,3]=torch.tensor([5.,6.])
        relative=cameras_to_first(c)
        torch.testing.assert_close(relative[:,0],torch.eye(4)[None])
        self.assertEqual(float(relative[0,1,0,3]),1.)
        sample=geometry_collate([PlaneScenes(1)[0]])
        p,d,c,scale=normalize_geometry(sample['points']*3,sample['depth']*3,
            torch.cat((torch.cat((sample['cameras'][...,:3,:3],sample['cameras'][...,:3,3:]*3),-1),sample['cameras'][...,3:,:]),-2),sample['valid'])
        torch.testing.assert_close(p,sample['points'])
        torch.testing.assert_close(d,sample['depth'])
        torch.testing.assert_close(c,sample['cameras'])
        torch.testing.assert_close(scale,torch.tensor([3.]))

    def test_rotation_6d_regular_and_degenerate(self):
        values=torch.cat((torch.randn(7,6),torch.zeros(1,6)),0).requires_grad_()
        R=rotation_6d_to_matrix(values)
        torch.testing.assert_close(R.transpose(-1,-2)@R,torch.eye(3).expand(8,3,3),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(torch.linalg.det(R),torch.ones(8),atol=2e-6,rtol=2e-6)
        R.sum().backward(); self.assertTrue(torch.isfinite(values.grad).all())

    def test_frame_independence_global_connection_and_mask(self):
        block=AlternatingAttention(16,4)
        x=torch.randn(2,3,5,16); valid=torch.ones(2,3,5,dtype=torch.bool)
        changed=x.clone(); changed[:,1]=torch.randn_like(changed[:,1])*4
        frame=block.frame_step(x,valid); changed_frame=block.frame_step(changed,valid)
        torch.testing.assert_close(frame[:,0],changed_frame[:,0])
        self.assertFalse(torch.allclose(block.global_step(x,valid)[:,0],block.global_step(changed,valid)[:,0]))
        valid[:,1]=False
        torch.testing.assert_close(block(x,valid)[:,0],block(changed,valid)[:,0])
        self.assertTrue(torch.isfinite(block(x,valid)).all())
        # 다른 scene은 global attention에서도 섞이지 않는다.
        changed=x.clone(); changed[1]*=100
        torch.testing.assert_close(block(x,torch.ones_like(valid))[0],block(changed,torch.ones_like(valid))[0])

    def test_masked_nan_loss_and_gradient(self):
        pred=torch.randn(2,4,3,requires_grad=True); conf=torch.zeros(2,4,requires_grad=True)
        target=torch.randn(2,4,3); target[:,2:]=float('nan')
        with torch.no_grad(): conf[:,2:]=float('nan')
        valid=torch.tensor([[1,1,0,0],[1,1,0,0]],dtype=torch.bool)
        loss=confidence_regression(pred,target,conf,valid); loss.backward()
        self.assertTrue(torch.isfinite(loss)); self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(float(pred.grad[:,2:].abs().sum()),0.)
        empty=confidence_regression(pred,target,conf,torch.zeros_like(valid))
        self.assertEqual(float(empty),0.)

    def test_model_shapes_gradient_and_invalid_view(self):
        sample=geometry_collate([PlaneScenes(1)[0],PlaneScenes(2)[1]])
        model=TinyVGGT(dim=16,layers=1)
        output=model(sample['images'],sample['view_valid'])
        self.assertEqual(output['depth'].shape,(2,3,16,16))
        torch.testing.assert_close(output['cameras'][:,0],torch.eye(4).expand(2,4,4))
        self.assertTrue((output['depth']>0).all())
        loss,_=geometry_loss(output,sample); loss.backward()
        self.assertGreater(float(model.patch.weight.grad.abs().sum()),0.)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        corrupted=sample['images'].clone(); corrupted[0,-1]=float('nan')
        torch.testing.assert_close(output['depth'][0,:2],model(corrupted,sample['view_valid'])['depth'][0,:2])

    def test_matching_known_onehot_descriptors_and_empty_mask(self):
        # 각 픽셀 특징을 one-hot으로 만들면 같은 특징의 위치가 대응 정답이다.
        features=torch.eye(9).T.reshape(1,9,3,3)
        query=torch.tensor([[[1.,1.],[2.,0.]]])
        uv,valid=match_query_points(features,features,query,temperature=.01)
        torch.testing.assert_close(uv,query,atol=1e-5,rtol=1e-5)
        self.assertTrue(valid.all())
        uv,valid=match_query_points(features,features,query,torch.zeros(1,3,3,dtype=torch.bool))
        self.assertFalse(valid.any()); self.assertEqual(float(uv.abs().sum()),0.)

    def test_real_npz_and_variable_view_collate(self):
        with tempfile.TemporaryDirectory() as directory:
            sample=PlaneScenes(1,views=2)[0]
            np.savez(Path(directory)/'scene.npz',images=sample['images'].numpy(),depth=sample['depth'].numpy(),
                     K=sample['K'].numpy(),c2w=sample['cameras'].numpy(),valid=sample['valid'].numpy())
            loaded=GeometryNPZDataset(directory)[0]
            torch.testing.assert_close(loaded['points'],sample['points'],atol=2e-6,rtol=2e-6)
            batch=geometry_collate([loaded,PlaneScenes(1,views=3)[0]])
            self.assertEqual(batch['images'].shape,(2,3,3,16,16))
            self.assertFalse(batch['view_valid'][0,2])

    def test_end_to_end_training_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'vggt.pt'
            model,history=train_model(PlaneScenes(8,seed=3),PlaneScenes(4,seed=300),epochs=2,
                                      checkpoint=path,config=dict(dim=16,layers=1))
            self.assertFalse(model.training); self.assertEqual(len(history),2)
            batch=geometry_collate([PlaneScenes(1,seed=400)[0]])
            out=predict(model,batch['images'],batch['view_valid'])
            restored=load_model(path)
            torch.testing.assert_close(out['depth'],predict(restored,batch['images'],batch['view_valid'])['depth'])
            self.assertTrue(torch.isfinite(out['points_from_depth']).all())


if __name__=='__main__': unittest.main()
