# Smart Fridge Vision 🥤

Computer vision for an unattended smart fridge: detect which soft drink a customer takes, follow it across the door line, and count it out (or back in) so the fridge can bill automatically.

> **Status: prototype.** This repo holds the vision part: the trained detector's results and the line-crossing counter. The shelf sensors and billing ran on separate hardware and are described under [System design](#system-design), not included as code.


![First live test: three brands detected on a live camera feed](assets/demo-first-test.gif)

*First live test of the early YOLO11-s model on a live camera feed, running at about 9 FPS on a laptop. It is an early iteration, shown as it was: it still drew duplicate boxes and occasionally fired on the tablecloth pattern. Both problems were gone in later tests with the final model, trained on roughly 20 times more images (see [How it got here](#how-it-got-here)).*

## The problem

A fridge that bills on its own has to answer one question reliably: *what left the fridge?* Each single signal fails in a different way:

| Situation | Camera alone | Shelf weight alone |
|---|---|---|
| Customer moves a bottle from one shelf to another | sees it never left | one shelf "lost" an item, another "gained" one |
| Customer takes an item where no camera can see it | misses it | sees the weight drop |
| Someone puts a stone (or a sandwich) on the shelf to replace a bottle | sees it is not one of our products | weight looks unchanged |

So the fridge combines both, and each covers the other's blind spot.

## System design

- **Two cameras**, mounted diagonally in the door corners, out of the customer's line of sight so they are hard to cover.
- **One force sensor (FSR) per shelf**, at the end of the shelf. From weight and torque it estimates which products are on the shelf, and dividing by the unit weight gives how many.
- **Vision** (this repo): a YOLO11 detector finds each drink; a line counter tracks it and records `+1` when it crosses the door line outward and `-1` when it comes back.
- **Fusion rule**: an item is billed when vision and weight agree, or when one of them is blind and the other is confident. An object the detector does not recognise as a product is never credited back as a returned item.
- **Edge deployment**: the detector was exported to ONNX and quantized to run on a Raspberry Pi 5. It was also brought up on an STM32N6 module (Cortex-M55 with an on-chip NPU) as a lower-power alternative; that firmware stayed with the control team and is not in this repo.

```
 cameras ──► YOLO11 detector ──► line counter ──┐
                                                ├──► fusion ──► invoice
 shelf FSRs ──► weight / torque ──► item count ─┘
```

## The detector

| | |
|---|---|
| Model | YOLO11-n (Ultralytics), transfer learning from COCO-pretrained weights |
| Classes | coca-cola, fanta, pepsi, sprite |
| Training | 40 epochs, 640 px, batch 16 |
| Precision | 0.92 |
| Recall | 0.94 |
| mAP@50 | 0.96 |
| mAP@50-95 | 0.61 |

Validation, per class (correct / total labelled objects):

| Class | Correct | Total | Recall |
|---|---|---|---|
| coca-cola | 2,785 | 2,905 | 95.9% |
| fanta | 2,607 | 2,686 | 97.1% |
| pepsi | 582 | 612 | 95.1% |
| sprite | 2,925 | 3,050 | 95.9% |

Confusion *between* brands is rare (31 cases out of 9,253); most errors are missed objects or false detections on background.

### Dataset

Roughly 7,400 training images in the final run (465 batches of 16 per epoch), from three sources:

- **~1,500 images collected from the web and labelled by hand** for this project.
- **Open-source datasets from Roboflow Universe** for the rest.
- **32 photos taken on the real fridge**, never used for training: they were always held out as the real-world test.

The dataset itself is not redistributed here.

### How it got here

The model went through about 14 training rounds. The first attempt used YOLO11-m: accurate, but the frame rate on a laptop was far too low for a live door camera, so the work moved to YOLO11-s and finally to YOLO11-n, the size that fits an edge device. Three of the rounds, from the saved training logs:

| When | Model | Image size | Epochs | Training set | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|
| Aug 2025 | YOLO11-s | 640 | 40 | ~350 images | 0.82 | 0.58 |
| Oct 2025 (run 14) | YOLO11-n | 480 | 60 | ~350 images | 0.98 | 0.72 |
| Nov 2025 (deployed) | YOLO11-n | 640 | 40 | ~7,400 images | 0.96 | 0.61 |

The first two were validated on fewer than 100 objects each, so their scores are noisy and **not comparable** with the last row, which was validated on 9,253 objects. The October numbers look better only because the test was small and easy; the November model is the one that held up on a large, varied validation set.

Ultralytics' own Raspberry Pi 5 benchmark (ONNX, 640 px) shows the same trade-off that drove this choice:

| Model | Inference time per image |
|---|---|
| YOLO11-n | 147 ms |
| YOLO11-s | 367 ms |
| YOLO11-m | 997 ms |

At roughly one frame per second, the medium model cannot follow a hand moving across a door line; the nano model can.

In our own tests on the Raspberry Pi 5, the quantized nano model ran between 5 and 35 FPS, mostly near the top of that range. That is well above the benchmark above for two reasons: the benchmark is measured at full precision with a 640 px input, while the deployed model was quantized and ran at a 320 px input, which is a quarter of the pixels per frame. The exact export format was not recorded.

The first live tests were done with PlayStation EyeToy cameras (PS2 and PS3), before moving to the final camera setup.

### Known limits

- **Class imbalance.** Pepsi has about 5,000 training labels against 27,000 to 29,000 for each other class. A later run that added more Pepsi data overfit, so this balanced-enough version was kept as the one to deploy.
- mAP@50-95 of 0.61 means boxes are found reliably but not tightly. That is enough for counting by box centre, which is all the counter needs.
- Four brands only. A new product needs new labelled data and retraining.

## The counter

`tracker.py` is plain Python with no dependencies:

- matches each detection to the nearest previous one **of the same class**, so two different drinks side by side do not swap identities;
- counts every crossing of the line, per class, in both directions;
- keeps an item alive for a few frames when a hand hides it.

```bash
python3 test_tracker.py                                        # 8 tests, no dependencies
pip install -r requirements.txt
python3 count_video.py --model weights/best.pt --source video.mp4 --show
```

## Files

| File | What it is |
|---|---|
| `tracker.py` | Line-crossing counter (nearest-centroid tracking, per-class net count) |
| `count_video.py` | Runs the detector on a video or camera and feeds the counter |
| `test_tracker.py` | 8 tests for the counter |
| `results/` | Training curves and confusion matrix |
| `weights/best.pt` | Trained YOLO11-n weights |
| `assets/demo-first-test.gif` | Clip from the first live test |

## References

Training, export and edge deployment followed the Ultralytics documentation:

- [Ultralytics YOLO docs](https://docs.ultralytics.com/) (train mode, transfer learning from pretrained weights, ONNX export)
- [Raspberry Pi guide and benchmarks](https://docs.ultralytics.com/guides/raspberry-pi/) (source of the timing table above)

## License

Code in this repo: MIT. The detector is built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; the trained weights follow that license.
