
# CMPE 401 — YOLO11n Object Detection on VisDrone

## 1. Project Overview

This project focuses on training and evaluating YOLO11n for object detection using the VisDrone dataset. The main goal is to understand the YOLO detection pipeline, analyze model performance, and investigate how changing input image resolution affects detection accuracy.

The project includes:

- Training a baseline YOLO11n model.
- Analyzing training and validation loss.
- Conducting a controlled experiment with a higher image resolution.
- Comparing detection performance and computational cost.
- Evaluating whether the modification improves object detection.

## 2. Dataset

The project uses the VisDrone2019-DET dataset, which contains aerial images captured by drones in different environments.

The dataset includes:

| Dataset Split | Images |
|---|---:|
| Training | 6,471 |
| Validation | 548 |
| Test-dev | 1,610 |

VisDrone contains 10 object classes:

1. Pedestrian
2. People
3. Bicycle
4. Car
5. Van
6. Truck
7. Tricycle
8. Awning-tricycle
9. Bus
10. Motor

The dataset was selected because it contains many small and densely packed objects, making it suitable for evaluating object detection performance at different input resolutions.

Training and evaluation were performed using the training and validation splits. The test-dev and challenge test sets were not evaluated in this project.

Dataset: [VisDrone GitHub](https://github.com/VisDrone/VisDrone-Dataset)

## 3. Environment and Tools

| Component | Specification |
|---|---|
| Programming Language | Python 3.11.9 |
| Framework | Ultralytics 8.4.220 |
| Deep Learning Library | PyTorch 2.15.0+cu132 |
| CUDA | 13.2 |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU (8 GB) |
| Model | YOLO11n |
| Operating System | Windows |

YOLO11n was selected because it is a lightweight object detection model with approximately 2.6 million parameters. Its relatively small size makes it suitable for training on a laptop GPU while still providing a useful baseline for object detection.

## 4. Part I - Baseline Model

The baseline model was trained using pretrained YOLO11n weights on the VisDrone dataset.

### Baseline Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n |
| Input Resolution | 640 × 640 |
| Epochs | 40 |
| Batch Size | 4 |
| Random Seed | 42 |
| Optimizer | Auto |
| Training Device | CUDA GPU |
| Training Time | 2.114 hours |

### Baseline Results

| Metric | Result |
|---|---:|
| Precision | 0.4144 |
| Recall | 0.3171 |
| mAP@50 | 0.2982 |
| mAP@50–95 | 0.1665 |

The baseline model showed consistent improvement in detection performance throughout training.

### Baseline Training Results

![Baseline training results](runs/cmpe401/baseline_640/results.png)

The figure shows the training and validation losses, precision, recall, and mAP across 40 epochs.

## 5. Part II - Loss Curve and Fitting Analysis

### Training and Validation Loss

The baseline model showed an overall decrease in all three loss components during training.

| Loss | Epoch 1 | Epoch 40 |
|---|---:|---:|
| Train Box Loss | 1.8958 | 1.5108 |
| Train Classification Loss | 1.9102 | 1.0383 |
| Train DFL Loss | 1.0241 | 0.8860 |
| Validation Box Loss | 1.7504 | 1.5046 |
| Validation Classification Loss | 1.4184 | 1.0803 |
| Validation DFL Loss | 0.9540 | 0.8865 |

### Training vs Validation Loss Comparison

![Training and Validation Loss Comparison](figures/comparison_loss_curves.png)

The figure compares training and validation losses for both input resolutions across 40 epochs.

All three loss components generally decreased during training. The validation losses followed a similar downward trend, indicating that both models continued improving on the validation dataset.

There was no clear evidence of significant overfitting in either model. However, the losses were still decreasing near the final epoch, suggesting that further training might improve performance.

The training losses and validation losses should not be interpreted as directly equivalent because training uses data augmentation, while validation uses a different evaluation process.

### Convergence Analysis

The training and validation losses generally decreased over the 40 epochs, indicating that the model was learning from the dataset.

Precision, recall, and mAP also increased during training. Although the rate of improvement slowed toward the final epochs, the validation metrics were still improving, suggesting that the model may benefit from additional training.

The model showed signs of approaching convergence but had not necessarily reached its optimal performance by epoch 40.

### Overfitting and Underfitting

There was no clear evidence of significant overfitting. The validation losses did not show a sustained increase while the training losses decreased.

However, the overall detection accuracy remained limited, particularly for smaller object classes. This does not necessarily indicate underfitting, as performance may also be affected by dataset complexity and object size.

### Possible Causes

The VisDrone dataset contains many small objects, crowded scenes, and objects with similar visual features. These characteristics make accurate detection more challenging.

The relatively small capacity of YOLO11n may also limit its ability to learn complex features.

Based on these observations, increasing input image resolution was selected as the next experiment to investigate whether preserving more image details could improve detection performance.

## 6. Part III - Structured Experimental Design

### Experiment Objective

The experiment investigates whether increasing input image resolution from **640 × 640 to 800 × 800** improves YOLO11n detection performance on the VisDrone dataset.

### Experimental Settings

| Parameter | Baseline | Experiment |
|---|---|---|
| Model | YOLO11n | YOLO11n |
| Pretrained Weights | yolo11n.pt | yolo11n.pt |
| Dataset | VisDrone | VisDrone |
| Epochs | 40 | 40 |
| Batch Size | 4 | 4 |
| Input Resolution | 640 × 640 | 800 × 800 |
| Random Seed | 42 | 42 |
| Optimizer | Auto | Auto |
| GPU | RTX 4070 | RTX 4070 |

Both experiments started from the same pretrained model and used the same main training settings.

Only the input image resolution was intentionally changed. This allows the effect of resolution to be evaluated while keeping other major experimental conditions consistent.

### Reason for the Modification

VisDrone contains many small objects that can lose visual details when images are resized to a lower resolution.

Increasing image resolution may help preserve these details and improve detection performance, especially for smaller objects such as bicycles, pedestrians, and motorcycles.

However, higher resolution also increases computational cost.

## 7. Part IV - Iterative Model Improvement

### Experimental Results

The experimental model was trained for 40 epochs using an input resolution of 800 × 800.

![Experiment 800 training results](runs/cmpe401/experiment_800/results.png)

### Quantitative Comparison

| Metric | Baseline 640 | Experiment 800 | Relative Change |
|---|---:|---:|---:|
| Precision | 0.4144 | 0.4756 | +14.76% |
| Recall | 0.3171 | 0.3645 | +14.95% |
| mAP@50 | 0.2982 | 0.3619 | +21.35% |
| mAP@50–95 | 0.1665 | 0.2086 | +25.30% |
| Training Time | 2.114 h | 3.371 h | +59.46% |

The results show that increasing the input resolution improved all four detection metrics.

### Final Performance Comparison

![Performance comparison](figures/comparison_metrics.png)

### mAP Comparison Across 40 Epochs

![mAP comparison](figures/comparison_map_curves.png)

The experimental model achieved higher validation mAP throughout training.

### Performance by Object Class

The improvement was observed across several object classes.

| Object Class | Baseline mAP@50 | Experiment mAP@50 |
|---|---:|---:|
| Pedestrian | 0.315 | 0.388 |
| Bicycle | 0.0668 | 0.111 |
| Car | 0.721 | 0.772 |
| Van | 0.344 | 0.407 |
| Bus | 0.405 | 0.486 |
| Motor | 0.318 | 0.422 |
| Awning-tricycle | 0.101 | 0.149 |

The improvements suggest that using a higher input resolution can help the model detect objects that are difficult to identify at lower resolutions.

However, smaller objects such as bicycles and awning-tricycles still had relatively low detection accuracy.

### Loss and Fitting Analysis

The experimental model also showed decreasing training and validation losses throughout the 40 epochs.

| Loss | Epoch 1 | Epoch 40 |
|---|---:|---:|
| Train Box Loss | 1.7692 | 1.4192 |
| Train Classification Loss | 1.8378 | 0.9828 |
| Train DFL Loss | 1.0398 | 0.9067 |
| Validation Box Loss | 1.6379 | 1.4177 |
| Validation Classification Loss | 1.3698 | 1.0313 |
| Validation DFL Loss | 0.9840 | 0.9176 |

The results did not show clear signs of significant overfitting. Both training and validation losses generally decreased, while validation mAP increased.

Compared with the baseline, the experimental model achieved lower final box and classification losses. However, its DFL losses were slightly higher.

### Computational Cost

Training at 800 × 800 resolution required 3.371 hours, compared with 2.114 hours for the baseline.

This represents approximately 59.46% additional training time.

Although the experimental model achieved better detection accuracy, it required more computational resources.

The results demonstrate a trade-off between detection accuracy and computational efficiency.

### Improvement Conclusion

Increasing image resolution from 640 × 640 to 800 × 800 successfully improved YOLO11n detection performance on the VisDrone validation dataset.

The experimental model achieved higher precision, recall, mAP@50, and mAP@50–95.

The results support using higher input resolution when detection accuracy is the priority, particularly for small objects. However, the additional computational cost should be considered.

## 8. Reproducing the Experiments

### Installation

Clone the repository:

```powershell
git clone https://github.com/kiellg/cmpe401-yolo-project.git
cd cmpe401-yolo-project
```

Create and activate a Python virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install PyTorch with CUDA support. The original experiments used the CUDA 13.2 build, which requires a compatible NVIDIA driver:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

Install Ultralytics and the analysis libraries:

```powershell
python -m pip install ultralytics==8.4.220 matplotlib pandas
```

### Dataset

The VisDrone dataset can be downloaded and converted automatically using the Ultralytics dataset configuration `VisDrone.yaml`.

### Baseline Training

From the repository root, define the output directory:

```powershell
$projectPath = Join-Path (Get-Location).Path "runs\cmpe401"
```

Run:

```powershell
yolo detect train model=yolo11n.pt data=VisDrone.yaml epochs=40 imgsz=640 batch=4 device=0 workers=0 seed=42 project="$projectPath" name=baseline_640
```

### Experimental Training

```powershell
yolo detect train model=yolo11n.pt data=VisDrone.yaml epochs=40 imgsz=800 batch=4 device=0 workers=0 seed=42 project="$projectPath" name=experiment_800
```

The two commands use the same training settings, except for the image resolution.

### Generate Comparison Graphs

The repository already contains the results of both completed training runs. To regenerate the comparison figures, run:

```powershell
python compare_yolo_runs.py
```

The script reads the training results from both experiments and generates the comparison figures in the `figures/` directory.

## 9. Project Files

```text
cmpe401-yolo-project/
|
|-- README.md
|-- .gitignore
|-- compare_yolo_runs.py
|
|-- figures/
|   |-- comparison_metrics.png
|   |-- comparison_map_curves.png
|
|-- runs/
|   |-- cmpe401/
|       |-- baseline_640/
|       |   |-- results.csv
|       |   |-- results.png
|       |   |-- args.yaml
|       |   |-- other evaluation figures
|       |
|       |-- experiment_800/
|       |   |-- results.csv
|       |   |-- results.png
|       |   |-- args.yaml
|       |   |-- other evaluation figures
|       |
|       |-- visdrone_trial/
|
|-- datasets/                 (excluded from Git)
|-- .venv/                    (excluded from Git)
```

### File Descriptions

- `compare_yolo_runs.py` — Compares the two experiments and generates graphs.
- `figures/` — Contains the mAP and final performance comparison graphs.
- `runs/cmpe401/baseline_640/` — Contains baseline experiment results.
- `runs/cmpe401/experiment_800/` — Contains experimental model results.
- `runs/cmpe401/visdrone_trial/` — Contains the initial one-epoch test.

Model weights and the full dataset are excluded from the GitHub repository due to file size. Training metrics, configuration files, and evaluation figures are included for reproducibility.

## 10. Limitations and Future Improvements

Although the higher-resolution model performed better, several limitations remain.

The experiments used only YOLO11n and a single training run per configuration. Results may vary with different random seeds, training durations, or model sizes.

The experiment also evaluated performance using the VisDrone validation set rather than the challenge test set. Therefore, the results do not necessarily represent performance on other datasets or unseen environments.

Future work could include:

- Training larger YOLO models, such as YOLO11s or YOLO11m.
- Increasing the number of training epochs.
- Testing different data augmentation strategies.
- Evaluating additional input resolutions.
- Comparing different YOLO versions.
- Evaluating performance on the VisDrone challenge test set.

These experiments could help identify configurations that provide a better balance between detection accuracy and computational efficiency.

## 11. Final Conclusion

This project successfully trained and evaluated YOLO11n on the VisDrone dataset and investigated the effect of input image resolution on object detection performance.

The baseline model achieved an mAP@50 of 0.2982, while the higher-resolution model achieved 0.3619, representing a relative improvement of approximately 21.35%.

Increasing image resolution improved detection accuracy but also increased training time by approximately 59.46%.

The training and validation loss curves showed consistent learning behavior without clear evidence of significant overfitting.

Overall, the experiment demonstrates that input image resolution is an important factor in object detection performance, especially when working with small and densely packed objects in aerial imagery.

The 800 × 800 model provided better detection accuracy, while the 640 × 640 baseline remained more efficient in terms of training time.

## References

1. Ultralytics. [YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11/)
2. Ultralytics. [GitHub Repository](https://github.com/ultralytics/ultralytics)
3. VisDrone. [VisDrone Dataset GitHub](https://github.com/VisDrone/VisDrone-Dataset)
4. Ultralytics. [Model Training Documentation](https://docs.ultralytics.com/modes/train/)
