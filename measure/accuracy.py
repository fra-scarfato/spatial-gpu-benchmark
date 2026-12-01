#!/usr/bin/env python3
"""accuracy.py - the predictions of a network variant (an FP32, FP16 or INT8 engine) on its validation set,
for analysis/accuracy.py to score: Top-1 and Top-5 for the classifiers, mAP for RetinaNet (the professor,
2026-12-01: the inference accuracy of every variant, against the FP32 reference, not per partition).

    python3 measure/accuracy.py classify <engine> <network> <out.csv> [N]   the first N evaluation images of
                                                                           the ImageNet validation set (all
                                                                           49 500 by default), sorted: the
                                                                           five best classes
    python3 measure/accuracy.py detect <engine> <coco-dir> <out.json> [N]  COCO val2017 (<coco-dir>/val2017,
                                                                           annotations/instances_val2017.json),
                                                                           the first N evaluation images (all
                                                                           4 500), sorted: the ids of the
                                                                           images and the detections in COCO
                                                                           format
    python3 measure/accuracy.py selftest                                  the decoding, on made-up heads

The images that calibrate INT8 (int8-calib.py CALIB: the sorted ImageNet validation files 1000-1499;
COCO_CALIB: the first 500 sorted COCO val2017 files) are never predicted: every variant of a network is
scored on the same images, and none of them taught INT8 its ranges (the protocol the user approved,
2026-12-01).

The engines run through int8-calib.py's Engine (TensorRT through libcudart: no pycuda on the board), one
image at a time, batch 1. The GPU is used: never while a queue runs.

Inputs. A classifier gets the runner's preprocessing (resize, centre crop, RGB: int8-calib.preprocess) with
the normalization its model was trained with: ImageNet mean and standard deviation for MobileNetV2 and
ResNet-50 (ONNX model zoo), the [0, 1] range for Inception-v3 (a Qualcomm AI Hub export: its metadata.json
gives value_range [0, 1], and the graph normalizes itself). The runner feeds every network ImageNet's
normalization, which does not change its latency.

RetinaNet (ONNX model zoo retinanet-9, from NVIDIA retinanet-examples at commit 0aba772) follows that
repository's data.py and box.py, with one change forced by the engine's fixed 480 x 640 input: the image is
scaled, keeping its aspect, to fit inside 480 x 640 (data.py fits the shorter side to a size and caps the
longer one, which for a landscape image is the same), normalized with ImageNet's mean and standard deviation,
and padded with zeros at the right and bottom (data.py pads to its stride the same way). Each of the five
levels is decoded as box.py's decode: the scores at least 0.05, the 1000 best, nine anchors per location
(ratios 1, 2, 0.5 and scales 4 x 2^(i/3), scale-major as generate_anchors), boxes from the deltas as
delta2box and clamped to the level. Then box.py's nms: per class, IoU above 0.5 suppressed, 100 kept. Boxes
go back to the image by the scale (infer.py) and are written as [x1, y1, x2 - x1 + 1, y2 - y1 + 1], class i
as the i-th category id of the annotations, as infer.py does with pycocotools' getCatIds().
"""
import csv
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# The normalization each classifier was trained with (mean, std); every other one ImageNet's
NORM = {"inception": (np.float32(0.0), np.float32(1.0))}
RATIOS, SCALES = (1.0, 2.0, 0.5), tuple(4 * 2 ** (i / 3) for i in range(3))
THRESHOLD, TOP_N, NMS_IOU, DETECTIONS = 0.05, 1000, 0.5, 100


def calib():
    """int8-calib.py as a module (its name has a dash); it loads TensorRT and libcudart, board only."""
    spec = importlib.util.spec_from_file_location("int8calib", os.path.join(HERE, "int8-calib.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def classify(engine, network, out, n=None):
    ic = calib()
    e = ic.Engine(engine)
    mean, std = NORM.get(network, (MEAN, STD))
    files = sorted(os.listdir(ic.DS))
    files = (files[:ic.CALIB.start] + files[ic.CALIB.stop:])[:n]
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "top1", "top2", "top3", "top4", "top5"])
        for f in files:
            logits = e(ic.preprocess(os.path.join(ic.DS, f), *e.input_hw(), mean, std))[0]
            w.writerow([f] + list(np.argsort(-logits, kind="stable")[:5]))
    print("%s: %d images -> %s" % (os.path.basename(engine), len(files), out))


def letterbox(path, height, width):
    """(1 x 3 x height x width input, scale): the image scaled to fit, normalized, zero-padded right and below."""
    import cv2          # on the board; the selftest runs without it
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = min(height / h, width / w)
    img = cv2.resize(img, (int(scale * w), int(scale * h)), interpolation=cv2.INTER_LINEAR)
    x = np.zeros((height, width, 3), np.float32)
    x[:img.shape[0], :img.shape[1]] = (img.astype(np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), scale


def anchors(stride):
    """The nine anchors of a level, [x1, y1, x2, y2] around the origin, as generate_anchors orders them."""
    scales = np.repeat(SCALES, len(RATIOS))[:, None]
    ratios = np.tile(RATIOS, len(SCALES))
    ws = np.sqrt(stride * stride / ratios)
    dwh = np.stack([ws, ws * ratios], 1)
    return np.concatenate([0.5 * (stride - dwh * scales), 0.5 * (stride + dwh * scales)], 1)


def decode(cls, box, stride):
    """(scores, boxes [x1 y1 x2 y2], classes) of one level: cls (anchors x classes, H, W) probabilities,
    box (anchors x 4, H, W) deltas; box.py's decode on the CPU."""
    a_n = len(RATIOS) * len(SCALES)
    c_n, (h, w) = cls.shape[0] // a_n, cls.shape[1:]
    flat = cls.ravel()
    keep = np.nonzero(flat >= THRESHOLD)[0]
    keep = keep[np.argsort(-flat[keep], kind="stable")[:TOP_N]]
    x, y, a, c = keep % w, (keep // w) % h, keep // c_n // h // w, (keep // w // h) % c_n
    deltas = box.reshape(a_n, 4, h, w)[a, :, y, x]
    anc = anchors(stride)[a] + np.stack([x, y, x, y], 1) * stride
    awh = anc[:, 2:] - anc[:, :2] + 1
    ctr = anc[:, :2] + 0.5 * awh + deltas[:, :2] * awh
    pwh = np.exp(deltas[:, 2:]) * awh
    hi = np.array([w, h]) * stride - 1
    boxes = np.concatenate([np.clip(ctr - 0.5 * pwh, 0, hi), np.clip(ctr + 0.5 * pwh - 1, 0, hi)], 1)
    return flat[keep], boxes, c


def nms(scores, boxes, classes):
    """The indices kept by box.py's nms: best first, a box suppressed by a better one of its class with IoU
    above NMS_IOU (boxes in pixels, +1 areas), at most DETECTIONS."""
    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    alive, kept = np.ones(len(scores), bool), []
    for i in order:
        if not alive[i]:
            continue
        kept.append(i)
        if len(kept) == DETECTIONS:
            break
        inter = np.prod(np.clip(np.minimum(boxes[:, 2:], boxes[i, 2:]) - np.maximum(boxes[:, :2], boxes[i, :2]) + 1,
                                0, None), 1)
        alive &= ~((inter / (area + area[i] - inter) > NMS_IOU) & (classes == classes[i]))
    return np.array(kept, int)


def detections(heads, hw):
    """(scores, boxes, classes) of one image from the ten heads {name: array}: the class heads have
    anchors x classes channels, the box heads anchors x 4; the levels pair up by their size, the stride is the
    input width over the level's. Heads in logits get the sigmoid the model applies otherwise."""
    a_n = len(RATIOS) * len(SCALES)
    box = {v.shape[-2:]: v for v in heads.values() if v.shape[-3] == a_n * 4}
    out = []
    for cls in (v for v in heads.values() if v.shape[-3] != a_n * 4):
        cls = cls.reshape(cls.shape[-3:])
        if cls.min() < 0 or cls.max() > 1:
            cls = 1 / (1 + np.exp(-cls))
        out.append(decode(cls, box[cls.shape[-2:]].reshape(a_n * 4, *cls.shape[-2:]), hw[1] // cls.shape[-1]))
    s, b, c = (np.concatenate(x) for x in zip(*out))
    k = nms(s, b, c)
    return s[k], b[k], c[k]


def detect(engine, coco, out, n=None):
    ic = calib()
    e = ic.Engine(engine)
    ann = json.load(open(os.path.join(coco, "annotations", "instances_val2017.json")))
    cats = [c["id"] for c in ann["categories"]]
    ids = {im["file_name"]: im["id"] for im in ann["images"]}
    names = [name for name, inp in e.io if not inp]
    hw = e.input_hw()
    names = sorted(ids)
    calib = set(names[ic.COCO_CALIB])
    dets, files = [], [f for f in names if f not in calib][:n]
    for f in files:
        x, scale = letterbox(os.path.join(coco, "val2017", f), *hw)
        heads = {name: v.reshape(e.buf[name][0].shape) for name, v in zip(names, e(x))}
        for s, (x1, y1, x2, y2), c in zip(*detections(heads, hw)):
            x1, y1, x2, y2 = (float(v) / scale for v in (x1, y1, x2, y2))
            dets.append(dict(image_id=ids[f], category_id=cats[int(c)], score=float(s),
                             bbox=[x1, y1, x2 - x1 + 1, y2 - y1 + 1]))
    json.dump(dict(images=[ids[f] for f in files], detections=dets), open(out, "w"))
    print("%s: %d images, %d detections -> %s" % (os.path.basename(engine), len(files), len(dets), out))


def selftest():
    # The anchors of stride 8: ratio 1, scale 4 is a 32 x 32 box centred on (4, 4)
    a = anchors(8)
    assert a.shape == (9, 4) and np.allclose(a[0], [-12, -12, 20, 20])
    assert np.allclose(a[1, 2] - a[1, 0], 32 / np.sqrt(2)) and np.allclose(a[1, 3] - a[1, 1], 32 * np.sqrt(2))
    # One level 2 x 3 with 2 classes: class 1 of anchor 0 at (x 2, y 1) scores 0.9, zero deltas, so the box is
    # that anchor moved to the cell: [-12 + 16, -12 + 8, 20 + 16, 20 + 8], clamped to [0, 3 x 8 - 1] x [0, 15]
    cls, box = np.zeros((18, 2, 3)), np.zeros((36, 2, 3))
    cls[1, 1, 2] = 0.9
    s, b, c = decode(cls, box, 8)
    assert np.allclose(s, [0.9]) and list(c) == [1] and np.allclose(b, [[4, 0, 23, 15]])
    # NMS: two class-0 boxes overlapping (IoU 0.81) keep the better one, a class-1 box over them survives
    boxes = np.array([[0, 0, 9, 9], [1, 1, 9, 9], [0, 0, 9, 9]], float)
    assert list(nms(np.array([0.5, 0.9, 0.7]), boxes, np.array([0, 0, 1]))) == [1, 2]
    print("  selftest passed")


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "selftest":
        selftest()
    elif cmd == "classify" and len(args) in (3, 4):
        classify(*args[:3], int(args[3]) if len(args) == 4 else None)
    elif cmd == "detect" and len(args) in (3, 4):
        detect(*args[:3], int(args[3]) if len(args) == 4 else None)
    else:
        sys.exit(__doc__.split("\n\n")[1])
