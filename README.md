# DICE-MOFS: A Many-Objective Feature Selection Framework Integrating Dice-Guided Search and Dual-Weighted XGBoost for Imbalanced High-Dimensional Medical Datasets

This repository contains the official MATLAB implementation of the paper:
> **"DICE-MOFS: A Many-Objective Feature Selection Framework Integrating Dice-Guided Search and Dual-Weighted XGBoost for Imbalanced High-Dimensional Medical Datasets"**
> *Authors: Nasrin ...*

## Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Citation](#citation)

## Overview
**DICE-MOFS** is a novel many-objective feature selection framework designed specifically for high-dimensional, class-imbalanced medical datasets. By integrating a **Dice-guided search strategy** with a **dual-weighted XGBoost/classification mechanism**, the framework optimizes multiple conflicting objectives, including sensitivity, specificity, precision, and the number of selected features (NSF), while maintaining numerical stability and diversity during the search process.

## Key Features
- **Dice-Guided Search:** Maximizes diversity and prevents premature convergence on highly imbalanced datasets.
- **Dual-Weighted Evaluation:** Integrates sample and feature weights (like XGB2W / dual-weight strategies) to handle skewed class distributions.
- **Many-Objective Optimization:** Tailored for complex Pareto-front search with high-dimensional objectives.

## Requirements
- MATLAB R2020a or later
- Statistics and Machine Learning Toolbox
- *(Optional)* XGBoost MATLAB interface (if utilizing the full dual-weighted XGBoost backend)

## How to Run
1. Clone this repository:
```bash
   git clone https://github.com/YourUsername/DICE-MOFS.git
   
