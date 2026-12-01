"""수치·축·mask 불변성과 업데이트 방향을 검증한다."""
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from src.vlm_exam_ops import (video_position_ids,multi_axis_rope,merge_video_grids,
    insert_visual_placeholders,masked_token_kl,compression_router_targets,response_logprobs,
    sequence_logprob,dpo_pair_loss,group_advantages,sequence_clipped_policy_loss,
    compression_demo,load_compression_checkpoint)


class TestVLMExamOps(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(8)

    def test_absolute_time_not_frame_number(self):
        slow=video_position_ids(torch.tensor([0.,1.]),2,3,2.)
        fast=video_position_ids(torch.tensor([0.,.5,1.]),2,3,2.)
        torch.testing.assert_close(slow[6:],fast[12:])
        self.assertEqual(slow[:6].tolist(),[[0,0,0],[0,0,1],[0,0,2],[0,1,0],[0,1,1],[0,1,2]])

    def test_rope_norm_and_common_shift_invariance(self):
        q=torch.randn(2,3,6,12);k=torch.randn_like(q)
        pos=torch.randn(2,6,3)
        a,b=multi_axis_rope(q,k,pos,(4,4,4))
        c,d=multi_axis_rope(q,k,pos+torch.tensor([1.,3.,5.]),(4,4,4))
        torch.testing.assert_close(a.norm(dim=-1),q.norm(dim=-1))
        torch.testing.assert_close(a@b.transpose(-1,-2),c@d.transpose(-1,-2),atol=3e-6,rtol=3e-6)
        with self.assertRaises(ValueError):multi_axis_rope(q,k,pos,(3,4,5))

    def test_merge_frame_order_odd_and_masked_nan(self):
        grid=torch.arange(18.).reshape(2,3,3,1)
        mask=torch.ones(2,3,3,dtype=torch.bool);mask[0,0,0]=False
        grid[0,0,0]=float("nan")
        out,valid=merge_video_grids([grid,torch.ones(1,2,2,1)],[mask,torch.ones(1,2,2,dtype=torch.bool)])
        self.assertEqual(out.shape,(2,8,4));self.assertEqual(valid.sum(1).tolist(),[8,1])
        torch.testing.assert_close(out[0,0],torch.tensor([0.,1.,3.,4.]))
        torch.testing.assert_close(out[0,4],torch.tensor([9.,10.,12.,13.]))
        self.assertTrue(torch.isfinite(out).all())

    def test_placeholder_counts_labels_and_gradient(self):
        ids=torch.tensor([[9,9,1,4,2],[9,1,5,2,0]])
        text=torch.randn(2,5,4,requires_grad=True)
        features=[torch.randn(2,4,requires_grad=True),torch.randn(1,4,requires_grad=True)]
        valid=ids!=0;labels=ids.clone()
        result,lab=insert_visual_placeholders(ids,text,features,9,valid,labels)
        self.assertEqual(lab.tolist(),[[-100,-100,1,4,2],[-100,1,5,2,-100]])
        result.square().sum().backward()
        self.assertGreater(float(features[0].grad.abs().sum()),0)
        self.assertEqual(float(text.grad[0,:2].abs().sum()),0)
        with self.assertRaises(ValueError):insert_visual_placeholders(ids,text,[features[0][:1],features[1]],9,valid)

    def test_masked_kl_identity_padding_and_teacher_frozen(self):
        teacher=torch.randn(2,4,5,requires_grad=True)
        student=teacher.detach().clone().requires_grad_(True)
        valid=torch.tensor([[1,1,0,0],[1,1,1,0]],dtype=torch.bool)
        self.assertAlmostEqual(float(masked_token_kl(student,teacher,valid)),0.,places=6)
        other=torch.randn(2,4,5,requires_grad=True)
        loss=masked_token_kl(other,teacher,valid);loss.backward()
        self.assertIsNone(teacher.grad);self.assertEqual(float(other.grad[~valid].abs().sum()),0)
        clean=other.detach().clone();clean[~valid]=float("nan")
        torch.testing.assert_close(masked_token_kl(clean,teacher,valid),loss.detach())
        empty=masked_token_kl(other,teacher,torch.zeros_like(valid))
        self.assertEqual(float(empty),0)

    def test_router_threshold_train_and_zero_guard(self):
        high=torch.tensor([0.,.1,.1,.1]);low=torch.tensor([0.,.1,.2,.4])
        labels,cutoff,ratio=compression_router_targets(high,low)
        self.assertTrue(torch.isfinite(ratio).all())
        self.assertEqual(float(ratio[0]),1.)
        self.assertEqual(labels.tolist(),[0,0,1,1])
        _,same,_=compression_router_targets(high[:1],low[:1],threshold=cutoff)
        self.assertEqual(same,cutoff)

    def test_causal_logprob_shift_and_mask(self):
        logits=torch.randn(2,5,7,requires_grad=True)
        labels=torch.tensor([[-100,-100,3,4,2],[-100,5,2,-100,-100]])
        values,mask=response_logprobs(logits,labels)
        self.assertEqual(mask.sum(1).tolist(),[3,2])
        manual=F.log_softmax(logits[0,1],0)[3]
        torch.testing.assert_close(values[0,1],manual)
        (-sequence_logprob(values,mask).mean()).backward()
        self.assertEqual(float(logits.grad[:,-1].abs().sum()),0)

    def test_dpo_preference_and_reference_stop_gradient(self):
        pc=torch.tensor([-2.],requires_grad=True);pr=torch.tensor([-4.],requires_grad=True)
        rc=torch.tensor([-3.],requires_grad=True);rr=torch.tensor([-3.],requires_grad=True)
        good=dpo_pair_loss(pc,pr,rc,rr)
        bad=dpo_pair_loss(pr,pc,rc,rr)
        self.assertLess(float(good),float(bad))
        good.backward();self.assertLess(float(pc.grad),0);self.assertGreater(float(pr.grad),0)
        self.assertIsNone(rc.grad);self.assertIsNone(rr.grad)

    def test_sequence_clipping_sign_and_padding(self):
        # ratio=2, positive advantage는 상한에서 clip되어 gradient 0.
        # ratio=2, negative advantage는 악화 방향이므로 gradient를 남긴다.
        new=torch.tensor([[0.,0.],[0.,0.]],requires_grad=True)
        old=torch.full((2,2),-torch.log(torch.tensor(2.)).item(),requires_grad=True)
        valid=torch.ones_like(new,dtype=torch.bool)
        adv=torch.tensor([1.,-1.],requires_grad=True)
        loss,ratio=sequence_clipped_policy_loss(new,old,valid,adv,.2)
        self.assertAlmostEqual(float(loss),.4,places=6);loss.backward()
        self.assertEqual(float(new.grad[0].abs().sum()),0)
        self.assertGreater(float(new.grad[1].abs().sum()),0)
        self.assertIsNone(old.grad);self.assertIsNone(adv.grad)
        padded=F.pad(new.detach(),(0,2),value=float('nan'))
        padded_old=F.pad(old.detach(),(0,2),value=float('nan'))
        extended=F.pad(valid,(0,2),value=False)
        again,_=sequence_clipped_policy_loss(padded,padded_old,extended,adv.detach(),.2)
        torch.testing.assert_close(again,loss.detach())

    def test_group_advantages_constant_and_separate_groups(self):
        a=group_advantages(torch.tensor([[1.,1.],[1.,0.]]))
        torch.testing.assert_close(a,torch.tensor([[0.,0.],[1.,-1.]]))

    def test_two_stage_compression_training_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'compression.pt'
            result=compression_demo(steps=50,router_steps=80,checkpoint=path)
            self.assertLess(result['last_loss'],result['first_loss']*.8)
            self.assertTrue(result['reload_equal'])
            student,router,state=load_compression_checkpoint(path)
            self.assertFalse(student.training);self.assertFalse(router.training)
            self.assertEqual(state['config'],{'dim':6,'vocab':4})


if __name__=='__main__':unittest.main()
