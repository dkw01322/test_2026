"""YOLO/BEV 과제의 resize·letterbox·crop 좌표 계약을 바꾸는 공통 부품.

실행: python -m src.image_geometry
이미지: float CHW [0,1]. 박스: 원본 이미지의 연속 경계 좌표 xyxy, 범위 [0,W]×[0,H].
카메라 K의 픽셀 중심 좌표(0..W-1)는 박스 경계 좌표와 구별한다.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class ResizeMap:
    source_hw: tuple[int,int]
    output_hw: tuple[int,int]
    resized_hw: tuple[int,int]
    top: int = 0
    left: int = 0

    @property
    def scale_xy(self):
        # round 후 실제 resize 크기를 사용한다. 명목상 동일 비율이어도 반올림으로
        # sx와 sy가 약간 달라질 수 있으므로 하나의 ratio만 저장하지 않는다.
        return self.resized_hw[1]/self.source_hw[1], self.resized_hw[0]/self.source_hw[0]


def validate_boxes(boxes: Tensor, hw: tuple[int,int]):
    if boxes.ndim!=2 or boxes.shape[-1]!=4 or not boxes.is_floating_point():
        raise ValueError('boxes는 float[M,4] xyxy여야 합니다.')
    if not torch.isfinite(boxes).all():raise ValueError('box에 NaN/Inf가 있습니다.')
    if (boxes[:,2:]<=boxes[:,:2]).any():raise ValueError('박스는 양의 폭/높이가 필요합니다.')
    h,w=hw
    lo=boxes.new_tensor([0,0,0,0]); hi=boxes.new_tensor([w,h,w,h])
    if ((boxes<lo)|(boxes>hi)).any():raise ValueError('원본 박스가 이미지 범위 밖입니다.')


def resize_detection(image: Tensor, boxes: Tensor, output_hw: tuple[int,int],
                     mode='letterbox', fill=114/255):
    """같은 기하 변환을 image와 box에 적용하고 역변환용 metadata를 반환한다.

    stretch: 가로/세로를 독립적으로 늘림. letterbox: 비율을 최대한 유지하고 중앙 pad.
    labels는 변하지 않으므로 호출자가 동일한 순서로 유지한다. 빈 boxes도 허용한다.
    """
    if image.ndim!=3 or image.shape[0]!=3 or not image.is_floating_point():
        raise ValueError('image는 float[3,H,W]여야 합니다.')
    h,w=image.shape[-2:]; oh,ow=output_hw
    if min(h,w,oh,ow)<1 or mode not in {'stretch','letterbox'}:
        raise ValueError('양수 크기와 stretch/letterbox mode가 필요합니다.')
    if boxes.device!=image.device:raise ValueError('image와 boxes device를 맞추세요.')
    if not torch.isfinite(image).all() or image.min()<0 or image.max()>1:
        raise ValueError('image 값 범위는 유한한 [0,1]입니다.')
    validate_boxes(boxes,(h,w))
    if mode=='stretch':rh,rw=oh,ow
    else:
        ratio=min(oh/h,ow/w)
        rh,rw=max(1,round(h*ratio)),max(1,round(w*ratio))
    top,left=(oh-rh)//2,(ow-rw)//2
    transform=ResizeMap((h,w),(oh,ow),(rh,rw),top,left)
    resized=F.interpolate(image[None],size=(rh,rw),mode='bilinear',align_corners=False)[0]
    output=image.new_full((3,oh,ow),fill)
    output[:,top:top+rh,left:left+rw]=resized
    sx,sy=transform.scale_xy
    scales=boxes.new_tensor([sx,sy,sx,sy]); offset=boxes.new_tensor([left,top,left,top])
    return output, boxes*scales+offset, transform


def restore_boxes(boxes: Tensor, transform: ResizeMap, clip=True):
    """decode後の 'モデル入力ピクセル xyxy' を元画像ピクセルへ戻す。

    normalized出力なら先にモデル入力の [W,H,W,H] を掛ける。先に原画像サイズを
    掛けるとletterbox paddingの分だけ間違う。padding領域の予測はclipで切れる。
    """
    sx,sy=transform.scale_xy
    offset=boxes.new_tensor([transform.left,transform.top]*2)
    scales=boxes.new_tensor([sx,sy,sx,sy])
    result=(boxes-offset)/scales
    if clip:
        h,w=transform.source_hw
        result=torch.maximum(result,torch.zeros_like(result))
        result=torch.minimum(result,result.new_tensor([w,h,w,h]))
    return result


def normalized_cxcywh(boxes: Tensor, image_hw: tuple[int,int]):
    """pixel xyxy → 전체 이미지 기준 normalized cxcywh. 셀 내부 좌표 변환은 별도다."""
    h,w=image_hw
    validate_boxes(boxes,(h,w))
    center=(boxes[:,:2]+boxes[:,2:])/2
    size=boxes[:,2:]-boxes[:,:2]
    return torch.cat((center,size),-1)/boxes.new_tensor([w,h,w,h])


def crop_detection(image: Tensor, boxes: Tensor, labels: Tensor,
                   crop_xyxy: tuple[int,int,int,int], min_visible=0.):
    """정수 crop 범위를 잘라내고 박스를 clip하여 면적 0/낮은 가시 비율의 물체를 제외.

    labels도 같은 keep으로 선택해야 한다. 반환 keep은 원래 box 목록의 bool index다.
    이는 사각형의 남은 면적 비율이며 물체의 실제 가림 정도를 추정하는 것은 아니다.
    """
    h,w=image.shape[-2:]
    validate_boxes(boxes,(h,w))
    if labels.shape!=(len(boxes),):raise ValueError('labels는 [M]이며 boxes와 대응해야 합니다.')
    if labels.device!=boxes.device:raise ValueError('boxes/labels device를 맞추세요.')
    x0,y0,x1,y1=crop_xyxy
    if not all(isinstance(x,int) for x in crop_xyxy) or not (0<=x0<x1<=w and 0<=y0<y1<=h):
        raise ValueError('crop은 이미지 안의 양의 정수 범위여야 합니다.')
    if not 0<=min_visible<=1:raise ValueError('min_visible은 0..1입니다.')
    translated=boxes-boxes.new_tensor([x0,y0,x0,y0])
    cropped=torch.minimum(torch.maximum(translated,torch.zeros_like(translated)),
                          boxes.new_tensor([x1-x0,y1-y0,x1-x0,y1-y0]))
    area=(boxes[:,2:]-boxes[:,:2]).prod(-1)
    kept_area=(cropped[:,2:]-cropped[:,:2]).clamp_min(0).prod(-1)
    keep=(kept_area>0)&(kept_area/area>=min_visible)
    return image[:,y0:y1,x0:x1],cropped[keep],labels[keep],keep


def resize_intrinsics(intrinsics: Tensor, transform: ResizeMap):
    """같은 resize+pad 변환을 K에 적용. 정수 위치가 pixel center인 규약.

    align_corners=False에서 u_new=(u_old+.5)*sx-.5+left이며 v도 동일하다.
    fx/fy뿐 아니라 principal point도 바뀐다. box 경계는 반 픽셀 항이 없으므로
    구별한다. 기존 processor가 다른 좌표 규약이면 그 변환 행렬을 사용한다.
    """
    if intrinsics.shape[-2:]!=(3,3):raise ValueError('intrinsics의 마지막 두 축은 3,3입니다.')
    sx,sy=transform.scale_xy
    affine=intrinsics.new_tensor([[sx,0,transform.left+(sx-1)/2],
                                  [0,sy,transform.top+(sy-1)/2],[0,0,1]])
    return affine @ intrinsics


def main():
    image=torch.zeros(3,30,50)
    boxes=torch.tensor([[5.,6.,35.,25.]])
    output,mapped,metadata=resize_detection(image,boxes,(64,64))
    restored=restore_boxes(mapped,metadata)
    torch.testing.assert_close(restored,boxes)
    print('image:',tuple(image.shape),'->',tuple(output.shape))
    print('original boxes:',boxes.tolist(),'model boxes:',mapped.tolist())
    print('normalized target:',normalized_cxcywh(mapped,(64,64)).tolist())
    print('roundtrip passed:',metadata)


if __name__=='__main__':main()
