"""YOLO의 shape 계약뿐 아니라 책임 선택/손실 마스킹/데이터 대응을 검증."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.yolo_v1 import (
    YoloConfig, TinyYoloV1, prepare_images, split_predictions, encode_targets,
    aligned_iou, responsible_boxes, yolo_loss, cell_boxes_to_xyxy,
    nms, decode_predictions, YoloTxtDataset, ToyDetectionDataset,
    detection_collate, train_model, load_model,
)


class YoloTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reported_shape_failure_and_fix(self):
        # 가능한 재현: NCHW 13채널 출력인데 마지막 축이 채널인 줄 알고 slice.
        pred_nchw = torch.zeros(64,13,4,4)
        self.assertEqual(pred_nchw[..., :10].numel(),13312)
        with self.assertRaises(RuntimeError):
            pred_nchw[..., :10].reshape(64,4,4,2,5)
        pred_nhwc = pred_nchw.permute(0,2,3,1).contiguous()
        boxes,classes = split_predictions(pred_nhwc,YoloConfig(4,2,3,64))
        self.assertEqual(boxes.shape,(64,4,4,2,5))
        self.assertEqual(classes.shape,(64,4,4,3))

    def test_image_contract_and_variable_batch_size(self):
        x = prepare_images(np.full((3,40,48,3),255,dtype=np.uint8),layout="NHWC")
        self.assertEqual(x.shape,(3,3,40,48))
        self.assertTrue((x==1).all())
        config = YoloConfig(grid=3,boxes=2,classes=4)
        model = TinyYoloV1(config)
        self.assertEqual(model(x).shape,(3,3,3,14))
        self.assertEqual(model(x[:1]).shape,(1,3,3,14))
        with self.assertRaises(ValueError):
            prepare_images(torch.full((1,3,32,32),255.0))
        with self.assertRaises(ValueError):
            split_predictions(torch.randn(2,14,3,3),config)

    def test_encode_grid_location_class_and_roundtrip(self):
        config = YoloConfig(4,2,3)
        boxes = [torch.tensor([[.65,.35,.2,.3]]),torch.empty(0,4)]
        labels = [torch.tensor([2]),torch.empty(0,dtype=torch.long)]
        target = encode_targets(boxes,labels,config)
        self.assertEqual(int(target["object_mask"].sum()),1)
        self.assertTrue(target["object_mask"][0,1,2])
        torch.testing.assert_close(target["boxes"][0,1,2],torch.tensor([.6,.4,.2,.3]))
        self.assertEqual(target["classes"][0,1,2].tolist(),[0,0,1])
        actual = cell_boxes_to_xyxy(target["boxes"].unsqueeze(-2),4)[0,1,2,0]
        torch.testing.assert_close(actual,torch.tensor([.55,.2,.75,.5]))

    def test_collisions_and_invalid_labels(self):
        config = YoloConfig(2,2,2)
        boxes = [torch.tensor([[.3,.3,.1,.1],[.3,.3,.2,.2]])]
        labels = [torch.tensor([0,1])]
        with self.assertRaises(ValueError):
            encode_targets(boxes,labels,config)
        target = encode_targets(boxes,labels,config,collision="largest")
        self.assertEqual(target["classes"][0,0,0].tolist(),[0,1])
        with self.assertRaises(ValueError):
            encode_targets([torch.tensor([[.1,.1,.5,.5]])],[torch.tensor([0])],config)
        with self.assertRaises(TypeError):
            encode_targets([boxes[0][:1]],[torch.tensor([0.0])],config)

    def test_responsibility_and_confidence_target(self):
        config = YoloConfig(1,2,2,64,"linear")
        target = encode_targets([torch.tensor([[.5,.5,.4,.4]])],[torch.tensor([1])],config)
        # 두 번째 박스가 GT와 완벽 일치, 첫 번째 박스는 더 작음.
        pred = torch.tensor([[[[.5,.5,.1,.1,0., .5,.5,.4,.4,1., 0.,1.]]]],requires_grad=True)
        boxes,_ = split_predictions(pred,config)
        resp,iou = responsible_boxes(boxes,target,1)
        self.assertEqual(resp.flatten().tolist(),[False,True])
        torch.testing.assert_close(iou.flatten(),torch.tensor([.0625,1.]))
        loss,detail = yolo_loss(pred,target,config,return_details=True)
        self.assertAlmostEqual(float(loss),0.0,places=5)
        # 비책임 box의 xywh는 오차가 있어도 좌표 손실에서 제외됨.
        pred2 = pred.detach().clone()
        pred2[...,4] = .5
        loss2,detail2 = yolo_loss(pred2,target,config,return_details=True)
        self.assertAlmostEqual(float(detail2["noobject_conf"]),.125,places=5)
        self.assertGreater(float(loss2),float(loss))

    def test_empty_targets_class_mask_and_finite_backward(self):
        config = YoloConfig(2,2,3)
        target = encode_targets([torch.empty(0,4)],[torch.empty(0,dtype=torch.long)],config)
        pred = torch.zeros(1,2,2,13,requires_grad=True)
        loss,detail = yolo_loss(pred,target,config,return_details=True)
        self.assertAlmostEqual(float(detail["class"]),0)
        self.assertAlmostEqual(float(detail["xy"]),0)
        self.assertAlmostEqual(float(detail["wh"]),0)
        self.assertAlmostEqual(float(detail["object_conf"]),0)
        self.assertGreater(float(detail["noobject_conf"]),0)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue((pred.grad[...,10:]==0).all())

    def test_iou_nms_and_decode(self):
        boxes = torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,1.],[2.,2.,3.,3.]])
        iou = aligned_iou(boxes[0],boxes)
        torch.testing.assert_close(iou,torch.tensor([1.,1.,0.]))
        self.assertEqual(nms(boxes,torch.tensor([.9,.8,.7])).tolist(),[0,2])
        config = YoloConfig(1,2,2,64,"linear")
        pred = torch.tensor([[[[.5,.5,.4,.4,.9, .5,.5,.4,.4,.8, .1,.9]]]])
        result = decode_predictions(pred,config,score_threshold=.2)[0]
        self.assertEqual(result["labels"].tolist(),[1])
        torch.testing.assert_close(result["scores"],torch.tensor([.81]))
        torch.testing.assert_close(result["boxes"],torch.tensor([[.3,.3,.7,.7]]))

    def test_txt_dataset_empty_label_and_collate(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)/"train"
            (base/"images").mkdir(parents=True)
            (base/"labels").mkdir()
            for name in ["a","b"]:
                Image.new("RGB",(30,20),(255,0,0)).save(base/"images"/f"{name}.png")
            (base/"labels"/"a.txt").write_text("1 0.5 0.5 0.4 0.6\n")
            (base/"labels"/"b.txt").write_text("")
            dataset = YoloTxtDataset(temp,"train",32)
            images,boxes,labels = detection_collate([dataset[0],dataset[1]])
            self.assertEqual(images.shape,(2,3,32,32))
            self.assertEqual(boxes[1].shape,(0,4))
            self.assertEqual(labels[0].dtype,torch.long)
            target = encode_targets(boxes,labels,YoloConfig(classes=2))
            self.assertEqual(int(target["object_mask"].sum()),1)

    def test_one_epoch_checkpoint_roundtrip(self):
        torch.manual_seed(7)
        config = YoloConfig(image_size=32)
        train = ToyDetectionDataset(7,32,seed=100)
        val = ToyDetectionDataset(3,32,seed=200)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"checkpoint.pt"
            model,history = train_model(train,val,config,epochs=1,batch_size=4,checkpoint=path)
            self.assertEqual(len(history),1)
            self.assertFalse(model.training)
            self.assertTrue(np.isfinite(history[0]["train_loss"]))
            loaded = load_model(path)
            x = torch.stack([val[0][0],val[1][0]])
            with torch.no_grad():
                torch.testing.assert_close(model(x),loaded(x))


if __name__ == "__main__":
    unittest.main()
