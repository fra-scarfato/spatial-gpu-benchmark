#!/usr/bin/env python3
"""accuracy.py - the inference accuracy of the network variants (FP32, FP16, INT8), from the predictions of
measure/accuracy.py: Top-1 and Top-5 on the ImageNet validation set for the classifiers, COCO mAP for
RetinaNet, and each variant's loss against FP32 (the professor, 2026-12-01).

    python3 analysis/accuracy.py topk <val-labels> <synsets> <pred.csv> [...]      Top-1, Top-5 (%) of each file,
                                                                                  and its loss against the
                                                                                  first one (FP32 first)
    python3 analysis/accuracy.py map <instances_val2017.json> <det.json> [...]    COCO mAP 0.5:0.95 and at 0.5 of
                                                                                  each file, and its loss against
                                                                                  the first; pycocotools, which
                                                                                  is not on the board
    python3 analysis/accuracy.py selftest

val-labels holds the synset of each validation image in file order (ILSVRC2012_val_00000001 first); synsets
the 1000 synsets sorted, whose index is the class index of the ONNX classifiers (tench, n01440764, is 0).
Their sources and checksums are in the datasets' README. measure/accuracy.py leaves out the images that
calibrated INT8, so a full run scores 49 500 ImageNet and 4 500 COCO images, the same for every variant. A
detection file holds the ids of the images it covers, so a partial run is scored on those images only.
"""
import csv
import json
import os
import sys


def topk(labels, synsets, pred):
    """(images, Top-1 %, Top-5 %) of one prediction file."""
    index = {s.strip(): i for i, s in enumerate(open(synsets)) if s.strip()}
    truth = [index[s.strip()] for s in open(labels) if s.strip()]
    n = top1 = top5 = 0
    for r in csv.DictReader(open(pred)):
        t = truth[int(r["image"][len("ILSVRC2012_val_"):][:8]) - 1]
        best = [int(r["top%d" % k]) for k in range(1, 6)]
        n, top1, top5 = n + 1, top1 + (best[0] == t), top5 + (t in best)
    return n, 100 * top1 / n, 100 * top5 / n


def coco_map(annotations, det):
    """(images, mAP 0.5:0.95 %, mAP 0.5 %) of one detection file."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    d = json.load(open(det))
    gt = COCO(annotations)
    ev = COCOeval(gt, gt.loadRes(d["detections"]), "bbox")
    ev.params.imgIds = sorted(d["images"])
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return len(d["images"]), 100 * ev.stats[0], 100 * ev.stats[1]


def show(results):
    """One line per file, the loss in points against the first."""
    ref = results[0][1:]
    for name, n, a, b in results:
        print("  %-40s %6d images  %6.2f %6.2f   loss %+6.2f %+6.2f" % (name, n, a, b, a - ref[1], b - ref[2]))


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "syn"), "w").write("n1\nn2\nn3\n")
        open(os.path.join(d, "lab"), "w").write("n3\nn1\n")
        with open(os.path.join(d, "pred.csv"), "w") as fh:
            fh.write("image,top1,top2,top3,top4,top5\n")
            fh.write("ILSVRC2012_val_00000001.JPEG,2,0,1,0,0\n")     # right at once
            fh.write("ILSVRC2012_val_00000002.JPEG,1,2,0,0,0\n")     # right third
        assert topk(*(os.path.join(d, f) for f in ("lab", "syn", "pred.csv"))) == (2, 50.0, 100.0)
    print("  selftest passed")


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "selftest":
        selftest()
    elif cmd == "topk" and len(args) >= 3:
        show([(os.path.basename(p), *topk(args[0], args[1], p)) for p in args[2:]])
    elif cmd == "map" and len(args) >= 2:
        show([(os.path.basename(p), *coco_map(args[0], p)) for p in args[1:]])
    else:
        sys.exit(__doc__.split("\n\n")[1])
