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

Original Research Notebook

The `Notebooks/` directory contains the original experimental implementation of STPBNet. The notebook retains the original module and variable names used during model development, which may differ from the terminology adopted in the manuscript. These naming differences do not indicate changes to the underlying architecture or computational operations.

Citation

If you use this implementation in your research, please acknowledge and cite the original research work.

Manuscript status: Under review.

The full bibliographic citation will be added following publication. Until then, please cite the software repository:

Lova-Pyla. Deep Learning for Shoreline Segmentation. GitHub repository. https://github.com/Lova-Pyla/shoreline-segmentation-deep-learning

