"""수치 계약, 경계 mask, 학습/저장 경로를 확인하는 CPU 회귀 테스트."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from src import vit
from src import swin_unet as sw


class ViTSwinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(3)

    def test_vit_resolution_and_gradient(self):
        model=vit.TinyViT(dim=24,depth=1,heads=3)
        out=model(torch.rand(2,3,40,28))
        self.assertEqual(out.shape,(2,4))
        out.square().mean().backward()
        self.assertGreater(model.pos_embed.grad.abs().sum().item(),0)
        self.assertGreater(model.patch_embed.weight.grad.abs().sum().item(),0)
        torch.testing.assert_close(model.position_embedding((10,7))[:,:1],model.pos_embed[:,:1])
        with self.assertRaises(ValueError):
            model(torch.rand(2,3,31,32))

    def test_vit_patch_linear_equivalence(self):
        model=vit.TinyViT(dim=24,depth=1,heads=3)
        image=torch.randn(2,3,32,32)
        patches=torch.nn.functional.unfold(image,4,stride=4).transpose(1,2)
        linear=torch.nn.functional.linear(patches,model.patch_embed.weight.flatten(1),model.patch_embed.bias)
        conv=model.patch_embed(image).flatten(2).transpose(1,2)
        torch.testing.assert_close(linear,conv)

    def test_vit_folder_classes_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split in ['train','val']:
                for name,color in [('red',(255,0,0)),('blue',(0,0,255))]:
                    path=root/split/name
                    path.mkdir(parents=True)
                    Image.new('RGB',(13,17),color).save(path/'one.png')
            train=vit.ImageFolderDataset(root/'train')
            val=vit.ImageFolderDataset(root/'val',class_names=train.class_names)
            self.assertEqual(train.class_names,['blue','red'])
            self.assertEqual(train[0][0].shape,(3,32,32))
            model=vit.TinyViT(dim=12,heads=3,depth=1,num_classes=2)
            hist,state=vit.fit(model,DataLoader(train,batch_size=2),DataLoader(val,batch_size=2),
                               epochs=2,checkpoint=root/'best.pt',class_names=train.class_names)
            restored,names=vit.load_model(root/'best.pt')
            self.assertFalse(model.training)
            self.assertFalse(restored.training)
            self.assertEqual(names,train.class_names)
            self.assertEqual(state['val_loss'],min(r['val_loss'] for r in hist))
            x=train[0][0][None]
            torch.testing.assert_close(model(x),restored(x))

    def test_window_roundtrip_noncontiguous(self):
        x=torch.arange(2*8*12*3).reshape(2,8,12,3).float().transpose(1,2)
        win=sw.window_partition(x,4)
        actual=sw.window_reverse(win,4,12,8,2)
        torch.testing.assert_close(actual,x)
        torch.testing.assert_close(win[0,:,0],x[0,:4,:4,0].reshape(-1))

    def test_shift_mask_blocks_wrap_but_connects_neighbors(self):
        allowed,(hp,wp),shift=sw.build_attention_mask(8,8,4,2)
        yy,xx=torch.meshgrid(torch.arange(8),torch.arange(8),indexing='ij')
        coord=torch.stack((yy,xx),-1)[None]
        rolled=torch.roll(coord,(-shift,-shift),(1,2))
        windows=sw.window_partition(rolled,4)
        distance=(windows[:,:,None,:]-windows[:,None,:,:]).abs()
        self.assertFalse((allowed & (distance.amax(-1)>3)).any().item())
        i=int(((windows[0]==torch.tensor([2,2])).all(-1)).nonzero()[0])
        j=int(((windows[0]==torch.tensor([4,2])).all(-1)).nonzero()[0])
        self.assertTrue(allowed[0,i,j])
        self.assertFalse(allowed.all())

    def test_padding_mask_and_all_blocked_attention(self):
        allowed,(hp,wp),shift=sw.build_attention_mask(7,6,4,2)
        self.assertEqual((hp,wp),(8,8))
        self.assertEqual(allowed.any(-1).sum().item(),42)
        attn=sw.WindowAttention(12,3,4)
        x=torch.randn(allowed.shape[0],16,12,requires_grad=True)
        out=attn(x,allowed)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(out[~allowed.any(-1)].abs().sum().item(),0)
        out.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(attn.relative_bias.grad.abs().sum().item(),0)

    def test_patch_expansion_is_learned_rearrangement(self):
        expand=sw.PatchExpanding(6,3,2)
        x=torch.randn(2,3,5,6,requires_grad=True)
        out=expand(x)
        self.assertEqual(out.shape,(2,6,10,3))
        out[...,0].sum().backward()
        self.assertGreater(expand.expand.weight.grad.abs().sum().item(),0)

    def test_swin_odd_resolution_and_backward(self):
        model=sw.TinySwinUNet(dim=12,heads=3)
        x=torch.rand(2,3,29,35)
        target=torch.randint(0,2,(2,1,29,35)).float()
        out=model(x)
        self.assertEqual(out.shape,target.shape)
        loss=sw.segmentation_loss(out,target)
        loss.backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        self.assertGreater(model.expand.expand.weight.grad.abs().sum().item(),0)

    def test_swin_dataset_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'images').mkdir()
            (root/'masks').mkdir()
            mask=np.zeros((11,13),np.uint8)
            mask[2:8,3:9]=255
            Image.fromarray(np.repeat(mask[...,None],3,-1)).save(root/'images'/'a.png')
            Image.fromarray(mask).save(root/'masks'/'a.png')
            ds=sw.BinaryMaskDataset(root,size=(17,19))
            x,y=ds[0]
            self.assertEqual(x.shape,(3,17,19))
            self.assertEqual(y.shape,(1,17,19))
            self.assertEqual(set(y.unique().tolist()),{0.,1.})
            train=DataLoader(sw.Rectangles(8,seed=0),batch_size=4)
            val=DataLoader(sw.Rectangles(4,seed=9000),batch_size=4)
            model=sw.TinySwinUNet(dim=12,heads=3)
            hist,state=sw.fit(model,train,val,epochs=2,checkpoint=root/'model.pt')
            restored=sw.load_model(root/'model.pt')
            self.assertFalse(restored.training)
            self.assertEqual(state['val_loss'],min(r['val_loss'] for r in hist))
            torch.testing.assert_close(model(x[None]),restored(x[None]))

if __name__=='__main__':
    unittest.main()
