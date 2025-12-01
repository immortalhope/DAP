# Data Analysis Project

This repository contains code for Data Anasys Project at UniWien.

## Project structure

Repository contains two main folders: 

### 1. `data/`:

Folder `data` contains 4 subfolders for different data sources, but no data itself. Inside of each folder there's code for data loading and preparation. [Delaney](https://www.kaggle.com/datasets/yeonseokcho/delaney) dataset and  [Omol25](https://huggingface.co/facebook/OMol25/blob/main/DATASET.md) dataset need to be downloaded from online sourses, others are fetched via the code. OMol25 is not used as the data source for training, so there is no need to load it, if not intrested.

### 2. `work/`:
Contains Gragh model definitions, training scripts and expirements on the data,  as well as the results of the runs.

## Requirements

This project requires:

- Python 3.10+
- pandas
- numpy
- matplotlib
- scipy
- scikit-learn
- rdkit
- polaris-lib
- fairchem (used for processing OMol25, but the data is not used in the training, so can skip it)
- torch
- torch_geometric

For installing **torch** and **torch_geometric** see instructions on: [Torch website](https://pytorch.org/get-started/locally/) (really recommend the instructions provided [here](https://github.com/pyg-team/pytorch_geometric/discussions/7866#discussioncomment-7970609).

All other dependencies can be found in `requirements.txt`.