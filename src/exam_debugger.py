"""시험 현장에서 재사용할 입력 계약·shape·gradient 점검 도구.

실행: python -m src.exam_debugger
모델을 자동으로 고치는 프로그램은 아니다. 틀린 최초 경계를 찾는 도구다.
프로젝트별로 학습 목적이 다르므로 loss 계산은 호출자가 함수로 제공한다.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Callable, Iterator
import argparse
import json
import torch
from torch import nn, Tensor


@dataclass(frozen=True)
class TensorSpec:
    """dims의 문자열은 배치 안에서 공유하는 축 이름, None은 자유 크기.

    예: images=("N",3,"H","W"), masks=("N",1,"H","W")이면 N/H/W가 같아야 함.
    bounds는 포함 구간. token ID의 유효 범위는 (0, vocab_size-1)처럼 지정한다.
    """
    dims: tuple[int | str | None, ...]
    dtypes: tuple[torch.dtype, ...] = ()
    finite: bool = True
    bounds: tuple[float, float] | None = None


def check_tensors(values: dict[str, Tensor], specs: dict[str, TensorSpec]) -> dict[str, int]:
    """이름별 shape/dtype/range와 서로 공유하는 축의 크기를 확인한다.

    이미지의 NHWC를 NCHW로 자동 추측해 바꾸지 않는다. 계약이 틀리면 멈추고
    실제 데이터 제공 형식을 확인한다. 0~255 float를 0~1로 가정하는 실수를 막는다.
    """
    symbols: dict[str, int] = {}
    for name, spec in specs.items():
        if name not in values or not isinstance(values[name], Tensor):
            raise ValueError(f"{name}: Tensor가 필요합니다.")
        x = values[name]
        if x.ndim != len(spec.dims):
            raise ValueError(f"{name}: shape={tuple(x.shape)}, 기대 축={spec.dims}")
        for axis, (actual, expected) in enumerate(zip(x.shape, spec.dims)):
            if isinstance(expected, int) and actual != expected:
                raise ValueError(f"{name} axis={axis}: {actual}, 기대={expected}")
            if isinstance(expected, str):
                if expected in symbols and symbols[expected] != actual:
                    raise ValueError(f"{name}: 공유 축 {expected}={actual}, 앞선 텐서는 {symbols[expected]}")
                symbols[expected] = actual
        if spec.dtypes and x.dtype not in spec.dtypes:
            raise TypeError(f"{name}: dtype={x.dtype}, 허용={spec.dtypes}")
        if spec.finite and not torch.isfinite(x).all():
            raise ValueError(f"{name}: NaN/Inf가 있습니다.")
        if spec.bounds is not None:
            lo, hi = spec.bounds
            if ((x < lo) | (x > hi)).any():
                raise ValueError(f"{name}: 값 범위는 [{lo},{hi}]여야 합니다.")
    return symbols


def describe(value):
    """실제 영상/라벨 값을 출력하지 않고 자료 구조와 축만 요약한다."""
    if isinstance(value, Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "device": str(value.device), "requires_grad": value.requires_grad}
    if isinstance(value, dict):
        return {str(key): describe(item) for key,item in value.items()}
    if isinstance(value, (tuple, list)):
        return [describe(item) for item in value]
    return type(value).__name__


@contextmanager
def trace_shapes(model: nn.Module, *, leaf_only: bool = True,
                 max_records: int = 100) -> Iterator[list[dict]]:
    """forward hook으로 각 계층 경계를 기록. 예외가 나도 hook을 반드시 제거한다.

    permute/view 같은 함수 연산은 Module이 아니므로 hook에 직접 잡히지 않는다.
    그 지점은 print(t.shape) 또는 check_tensors를 추가해야 한다.
    """
    records, handles = [], []
    for name, module in model.named_modules():
        if leaf_only and any(module.children()):
            continue
        def hook(mod, inputs, output, name=name):
            if len(records) < max_records:
                records.append({"layer": name or "<root>", "type": type(mod).__name__,
                                "input": describe(inputs), "output": describe(output)})
        handles.append(module.register_forward_hook(hook))
    try:
        yield records
    finally:
        for handle in handles:
            handle.remove()


def gradient_report(model: nn.Module) -> dict:
    """None/0/nonfinite 경사를 구별한다. 0 경사 한 개만으로 오류라고 단정하지 않는다."""
    groups = {"trainable": 0, "frozen": 0, "nonzero_grad": [], "zero_grad": [],
              "missing_grad": [], "nonfinite_grad": [], "frozen_with_grad": []}
    for name,p in model.named_parameters():
        groups["trainable" if p.requires_grad else "frozen"] += p.numel()
        if not p.requires_grad:
            if p.grad is not None:
                groups["frozen_with_grad"].append(name)
            continue
        if p.grad is None:
            groups["missing_grad"].append(name)
        elif not torch.isfinite(p.grad).all():
            groups["nonfinite_grad"].append(name)
        elif p.grad.count_nonzero().item() == 0:
            groups["zero_grad"].append(name)
        else:
            groups["nonzero_grad"].append(name)
    return groups


def check_optimizer_coverage(model: nn.Module, optimizer) -> None:
    """학습할 파라미터를 optimizer 생성 뒤 추가/교체한 실수를 찾는다."""
    in_optimizer = {id(p) for group in optimizer.param_groups for p in group["params"]}
    missing = [name for name,p in model.named_parameters() if p.requires_grad and id(p) not in in_optimizer]
    if missing:
        raise ValueError("optimizer에서 빠진 학습 파라미터: " + ", ".join(missing))


def inspect_one_step(model: nn.Module, compute_loss: Callable[[], Tensor], optimizer=None) -> dict:
    """실제 배치 하나에서 forward→loss→backward→선택적 optimizer.step을 확인.

    compute_loss()는 scalar Tensor를 반환해야 한다. mode는 호출자가 설정한다.
    동결 백본 eval 유지 같은 모델별 규칙을 이 함수가 덮어쓰지 않는다.
    optimizer=None이면 가중치는 변경하지 않지만 .grad는 새로 계산한다.
    """
    model.zero_grad(set_to_none=True)
    if optimizer is not None:
        check_optimizer_coverage(model, optimizer)
    before = {name:p.detach().clone() for name,p in model.named_parameters()
              if p.requires_grad} if optimizer is not None else {}
    with trace_shapes(model) as records:
        loss = compute_loss()
        if not isinstance(loss, Tensor) or loss.ndim != 0:
            raise ValueError("loss는 reduction이 끝난 scalar Tensor여야 합니다.")
        if not torch.isfinite(loss):
            raise ValueError("loss에 NaN/Inf가 있습니다. 빈 mask/0으로 나누기부터 확인하세요.")
        if not loss.requires_grad:
            raise RuntimeError("loss에 경로가 없습니다. detach/item/no_grad 또는 동결 설정을 확인하세요.")
        loss.backward()
    report = gradient_report(model)
    if report["nonfinite_grad"]:
        raise RuntimeError("유한하지 않은 gradient: " + ", ".join(report["nonfinite_grad"]))
    if not report["nonzero_grad"]:
        raise RuntimeError("학습 파라미터에 0이 아닌 경사가 없습니다. 정답/mask/동결 경로를 확인하세요.")
    updated = []
    if optimizer is not None:
        optimizer.step()
        updated = [name for name,p in model.named_parameters()
                   if name in before and not torch.equal(before[name],p.detach())]
    return {"loss": float(loss.detach()), "gradient": report,
            "updated_parameters": updated, "trace": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    from src.yolo_v1 import TinyYoloV1, YoloConfig, encode_targets, yolo_loss
    config = YoloConfig(classes=3)
    model = TinyYoloV1(config).train()
    images = torch.rand(args.batch_size,3,32,32)
    boxes = [torch.tensor([[.5,.5,.25,.25]]) for _ in range(len(images))]
    labels = [torch.tensor([i%3]) for i in range(len(images))]
    target = encode_targets(boxes,labels,config)
    check_tensors({"images":images}, {"images":TensorSpec(("N",3,"H","W"),
        (torch.float32,),bounds=(0,1))})
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
    report = inspect_one_step(model,lambda:yolo_loss(model(images),target,config),optimizer)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
