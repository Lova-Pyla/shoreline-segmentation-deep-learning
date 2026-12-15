 Deep Learning for Shoreline Segmentation

This repository contains the implementation of a deep-learning framework for land–water segmentation and shoreline extraction from remote-sensing imagery.

 Architecture

The proposed architecture is based on a U-Net framework and incorporates four feature-refinement modules:

- SFHB: Spatial Feature Highlighting Block
- MSCM: Multi-Scale Contextual Modulation Module
- GRIM: Global Relational Interaction Module
- RLFRM: Regional–Local Feature Refinement Module

An auxiliary Signed Distance Field (SDF) head provides geometric supervision during training.

 Datasets

Experiments were conducted using two datasets:

- Sentinel-1 Sea–Land Segmentation V1.1
- YTU-WaterNet

The datasets are not included in this repository and should be obtained from their respective original sources.

 Repository Structure

- `models/` – Model architecture and feature-refinement modules.
- `datasets/` – Dataset loading and SDF generation.
- `training/` – Model training implementation.
- `evaluation/` – Testing and evaluation metrics.

Evaluation Metrics

The implementation supports pixel-wise and boundary-based evaluation, including:

- Dice and IoU
- Accuracy, Precision, Recall and F1-score
- Average Symmetric Surface Distance (ASSD)
- 95th Percentile Hausdorff Distance (HD95)
- Boundary IoU (B-IoU)

Reproducibility

The implementation is provided to support research reproducibility. Please refer to the source code for the model configuration, training procedure, and evaluation settings.

Citation

The corresponding research article citation will be added upon publication.

Dataset Configuration

Experiments were conducted using two publicly available datasets:

- Sentinel-1 Sea–Land Segmentation V1.1: Images are provided as 512 × 512 patches with three replicated grayscale channels. The nominal spatial resolution is 10 m per pixel.
- YTU-WaterNet: Images are provided as 512 × 512 patches using Landsat-8 OLI Blue (B2), Red (B4), and Near-Infrared (B5) bands. The nominal spatial resolution is 30 m per pixel.

Both datasets use binary land–water masks. The datasets are not included in this repository and must be obtained from their respective original sources.

For shoreline metric calculations, use the corresponding spatial resolution: 10 m/pixel for Sentinel-1 and 30 m/pixel for YTU-WaterNet.

Implementation Note: The repository includes the original Jupyter notebook containing the complete experimental workflow and an organized implementation of the proposed STPBNet architecture. The module names in the organized implementation follow the terminology used in the manuscript. Both implementations represent the same architectural operations.
