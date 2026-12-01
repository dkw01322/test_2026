import unittest
import torch
from torch import nn
from src.exam_debugger import TensorSpec, check_tensors, trace_shapes, inspect_one_step


class DebuggerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)

    def test_symbolic_axes_and_dtype(self):
        specs={"x":TensorSpec(("N",3,"H","W"),(torch.float32,),bounds=(0,1)),
               "mask":TensorSpec(("N",1,"H","W"),(torch.long,))}
        check_tensors({"x":torch.rand(2,3,4,5),"mask":torch.zeros(2,1,4,5,dtype=torch.long)},specs)
        with self.assertRaises(ValueError):
            check_tensors({"x":torch.rand(2,3,4,5),"mask":torch.zeros(2,1,5,4,dtype=torch.long)},specs)
        with self.assertRaises(TypeError):
            check_tensors({"x":torch.rand(2,3,4,5),"mask":torch.zeros(2,1,4,5)},specs)

    def test_hooks_removed_even_on_error(self):
        model=nn.Sequential(nn.Linear(3,4),nn.ReLU(),nn.Linear(4,1))
        with self.assertRaises(RuntimeError):
            with trace_shapes(model) as rows:
                model(torch.randn(2,5))
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))
        with trace_shapes(model) as rows:
            model(torch.randn(2,3))
        self.assertEqual(len(rows),3)

    def test_one_step_updates_trainable_only(self):
        model=nn.Sequential(nn.Linear(3,4),nn.Tanh(),nn.Linear(4,1))
        model[0].requires_grad_(False)
        old=model[0].weight.detach().clone()
        x=torch.randn(3,3)
        opt=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.01)
        report=inspect_one_step(model,lambda:(model(x)-1).square().mean(),opt)
        self.assertTrue(report['updated_parameters'])
        torch.testing.assert_close(old,model[0].weight)
        self.assertFalse(report['gradient']['frozen_with_grad'])

    def test_missing_optimizer_parameters_detected(self):
        model=nn.Sequential(nn.Linear(3,4),nn.Linear(4,1))
        opt=torch.optim.SGD(model[0].parameters(),lr=.01)
        with self.assertRaisesRegex(ValueError,'optimizer'):
            inspect_one_step(model,lambda:model(torch.randn(2,3)).sum(),opt)

    def test_detached_loss_and_nonfinite_fail(self):
        model=nn.Linear(3,1)
        with self.assertRaisesRegex(RuntimeError,'경로'):
            inspect_one_step(model,lambda:model(torch.randn(2,3)).sum().detach())
        with self.assertRaisesRegex(ValueError,'NaN'):
            inspect_one_step(model,lambda:model(torch.randn(2,3)).sum()*float('nan'))


if __name__=='__main__':unittest.main()
