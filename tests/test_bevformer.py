"""BEV 좌표·마스크·시간 정렬의 조용한 오류를 잡는 작은 검증."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.bevformer_toy import (
    BEVConfig, bev_reference_points, project_reference_points, sample_camera_features,
    masked_softmax, SpatialCrossAttention, warp_previous_bev, TinyBEVFormer,
    camera_rig, planar_pose, ToyGroundScenes, NPZBEVDataset, occupancy_loss,
    forward_batch, train_model, load_model, stream_step,
    TemporalTwoFrameAttention,
)


class BEVFormerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_reference_cell_centers_and_axis_order(self):
        c=BEVConfig(height=2,width=2,x_min=-1,x_max=1,y_min=-1,y_max=1,heights=(0.,1.))
        points=bev_reference_points(c)
        torch.testing.assert_close(points[:,0,:2],torch.tensor([[-.5,-.5],[.5,-.5],[-.5,.5],[.5,.5]]))
        torch.testing.assert_close(points[:,:,2],torch.tensor([[0.,1.]]).expand(4,2))

    def test_projection_front_behind_and_image_bounds(self):
        points=torch.tensor([[[[0.,0.,2.]],[[0.,0.,-1.]],[[100.,0.,2.]]]])
        transform=torch.eye(4)[None,None]
        k=torch.tensor([[[[2.,0.,1.],[0.,2.,1.],[0.,0.,1.]]]])
        uv,depth,valid=project_reference_points(points,transform,k,(4,4))
        torch.testing.assert_close(uv[0,0,0,0],torch.tensor([1.,1.]))
        self.assertEqual(valid.flatten().tolist(),[True,False,False])
        self.assertEqual(float(depth[0,0,1,0]),-1.)

    def test_grid_sample_pixel_centers_and_invalid_nan(self):
        features=torch.arange(8.).reshape(1,1,1,2,4)
        uv=torch.tensor([[[[[[3.,1.],[1.,0.],[float('nan'),float('nan')]]]]]])
        valid=torch.tensor([[[[[True,True,False]]]]])
        values=sample_camera_features(features,uv,valid,(2,4))
        torch.testing.assert_close(values.flatten(),torch.tensor([7.,1.,0.]))
        # 특징 맵이 이미지의 절반 크기여도 같은 extent일 때 픽셀 중심 매핑 유지.
        small=torch.arange(4.).reshape(1,1,1,2,2)
        uv=torch.tensor([[[[[[.5,.5],[2.5,2.5]]]]]])
        values=sample_camera_features(small,uv,torch.ones(uv.shape[:-1],dtype=torch.bool),(4,4))
        torch.testing.assert_close(values.flatten(),torch.tensor([0.,3.]))

    def test_masked_softmax_all_invalid_and_gradient(self):
        scores=torch.randn(2,3,requires_grad=True)
        mask=torch.tensor([[False,False,False],[True,False,True]])
        weights=masked_softmax(scores,mask)
        torch.testing.assert_close(weights[0],torch.zeros(3))
        self.assertEqual(float(weights[1,1]),0.)
        self.assertAlmostEqual(float(weights[1].sum()),1.)
        (weights.square().sum()).backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_spatial_all_cameras_invalid_stays_finite(self):
        c=BEVConfig(height=3,width=4,heights=(0.,),dim=8)
        layer=SpatialCrossAttention(c)
        feature=torch.randn(1,2,8,8,8,requires_grad=True)
        k,t=camera_rig(2,8)
        t[:,2,3]=-100  # 모든 참조점이 카메라 뒤쪽으로 가는 조건
        bev,seen=layer(feature,k[None],t[None],(8,8))
        self.assertFalse(seen.any())
        self.assertTrue(torch.isfinite(bev).all())
        bev.square().sum().backward()
        self.assertTrue(torch.isfinite(feature.grad).all())
        self.assertEqual(float(feature.grad.abs().sum()),0.)

    def test_invalid_camera_content_cannot_affect_prediction(self):
        c=BEVConfig(height=4,width=4,dim=8)
        model=TinyBEVFormer(c).eval()
        k,t=camera_rig(2,16)
        images=torch.rand(1,2,3,16,16)
        valid=torch.tensor([[True,False]])
        first=model(images,k[None],t[None],camera_valid=valid)['logits']
        images[:,1]=float('nan')
        second=model(images,k[None],t[None],camera_valid=valid)['logits']
        torch.testing.assert_close(first,second)
        self.assertTrue(torch.isfinite(second).all())

    def test_warp_identity_and_translation_direction(self):
        c=BEVConfig(height=3,width=4)
        original=torch.randn(2,3,3,4)
        identity=torch.eye(4).expand(2,-1,-1).clone()
        warped,valid=warp_previous_bev(original,identity,c)
        torch.testing.assert_close(warped,original,atol=2e-6,rtol=2e-6)
        self.assertTrue(valid.all())
        ramp=torch.arange(4.).reshape(1,1,1,4).expand(1,1,3,4).clone()
        shift=planar_pose(x=1.)[None]  # 1m = 1 BEV cell. 현재 x는 이전 좌표계의 x+1에 대응.
        warped,valid=warp_previous_bev(ramp,shift,c)
        torch.testing.assert_close(warped[0,0,1],torch.tensor([1.,2.,3.,0.]),atol=1e-6,rtol=1e-6)
        self.assertEqual(valid[0,0,1].tolist(),[True,True,True,False])

    def test_warp_invalid_history_nan_and_nonplanar_rejection(self):
        c=BEVConfig(height=2,width=2)
        old=torch.ones(1,2,2,2);old[:,:,0,0]=float('nan')
        mask=torch.ones(1,1,2,2,dtype=torch.bool);mask[:,:,0,0]=False
        warped,valid=warp_previous_bev(old,torch.eye(4)[None],c,mask)
        self.assertTrue(torch.isfinite(warped).all());self.assertFalse(valid[0,0,0,0])
        wrong=torch.eye(4)[None];wrong[:,2,3]=1
        with self.assertRaises(ValueError):warp_previous_bev(old,wrong,c,mask)

    def test_full_forward_temporal_and_offset_gradient(self):
        c=BEVConfig(height=6,width=6,dim=8)
        data=ToyGroundScenes(3,c,image_size=16,cameras=2,seed=100)
        batch=next(iter(DataLoader(data,batch_size=3)))
        model=TinyBEVFormer(c)
        result=forward_batch(model,batch)
        self.assertEqual(result['logits'].shape,(3,1,6,6))
        loss=occupancy_loss(result['logits'],batch['target']);loss.backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertGreater(float(model.spatial.offset.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.temporal_gate.weight.grad.abs().sum()),0)

    def test_stream_state_is_detached_and_scene_reset(self):
        c=BEVConfig(height=4,width=4,dim=8)
        model=TinyBEVFormer(c)
        data=ToyGroundScenes(1,c,image_size=16,cameras=2)
        batch=next(iter(DataLoader(data,batch_size=1)))
        args=(model,batch['images'],batch['intrinsics'],batch['ego_to_camera'],torch.eye(4)[None])
        probability,state=stream_step(*args)
        repeated,_=stream_step(*args,state=None)
        torch.testing.assert_close(probability,repeated)
        self.assertFalse(state['bev'].requires_grad)
        second,_=stream_step(*args,state=state)
        self.assertTrue(torch.isfinite(second).all())
        # 현재 카메라가 모두 끊겨도 pose가 같고 과거에 관측된 셀의 유효성을 유지.
        _,history_only=stream_step(*args,state=state,camera_valid=torch.zeros(1,2,dtype=torch.bool))
        torch.testing.assert_close(history_only['visible'],state['visible'])

    def test_temporal_attention_missing_history_and_gradient(self):
        layer=TemporalTwoFrameAttention(4)
        current=torch.randn(2,4,3,3,requires_grad=True)
        previous=torch.randn_like(current,requires_grad=True)
        valid=torch.ones(2,1,3,3,dtype=torch.bool);valid[0]=False
        output=layer(current,previous,valid)
        torch.testing.assert_close(output[0],current[0])
        output.square().sum().backward()
        self.assertEqual(float(previous.grad[0].abs().sum()),0.)
        self.assertGreater(float(previous.grad[1].abs().sum()),0.)

    def test_npz_input_adapter_and_missing_pose(self):
        c=BEVConfig(height=4,width=4)
        sample=ToyGroundScenes(1,c,image_size=16,cameras=2)[0]
        with tempfile.TemporaryDirectory() as tmp:
            arrays={key:value.numpy() for key,value in sample.items()}
            arrays['images']=(arrays['images']*255).astype(np.uint8)
            np.savez(Path(tmp)/'sample.npz',**arrays)
            row=NPZBEVDataset(tmp)[0]
            self.assertEqual(row['images'].dtype,torch.float32)
            self.assertLessEqual(float(row['images'].max()),1.)
            arrays['images']=sample['images'].numpy().copy()
            arrays['images'][0]=np.nan  # sample 0의 camera_valid[0]은 False.
            np.savez(Path(tmp)/'sample.npz',**arrays)
            self.assertTrue(torch.isfinite(NPZBEVDataset(tmp)[0]['images']).all())
            del arrays['current_to_previous'];np.savez(Path(tmp)/'sample.npz',**arrays)
            with self.assertRaises(ValueError):NPZBEVDataset(tmp)[0]

    def test_train_and_checkpoint_restoration(self):
        c=BEVConfig(height=4,width=4,dim=8)
        train=ToyGroundScenes(6,c,image_size=16,cameras=2,seed=100)
        val=ToyGroundScenes(3,c,image_size=16,cameras=2,seed=900)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'best.pt'
            model,history=train_model(train,val,c,epochs=2,batch_size=4,checkpoint=path)
            self.assertEqual(len(history),2);self.assertFalse(model.training)
            other=load_model(path)
            batch=next(iter(DataLoader(val,batch_size=2)))
            with torch.no_grad():
                torch.testing.assert_close(forward_batch(model,batch)['logits'],forward_batch(other,batch)['logits'])


if __name__=='__main__':unittest.main()
