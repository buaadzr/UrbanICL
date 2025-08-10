# Urban In-context Learning: A New Paradigm for Urban Indicator Prediction (UrbanICL)

This repository contains the code for the UrbanICL project.

## Project Structure

## Description

This project focuses on urban indicator prediction, likely involving urban data analysis and image processing, given the presence of `ContextModel.py`, `utils.py` (which handles image processing and metrics), and `contextualized_downstream.py` (which orchestrates the training and evaluation of models).

## Installation

To set up the environment, you will need Python and the necessary libraries. Install the following based on the code:

```bash
pip install torch
pip install transformers
pip install scikit-learn
pip install pandas
```

## Usage

The main entry point for running the experiments appears to be `contextualized_downstream.py`. You can run it with various arguments to control the dataset, model, and training parameters.

Example:

```bash
python contextualized_downstream.py --dataset Shanghai --data_type pop
```

Refer to the `create_args()` function in `contextualized_downstream.py` for a full list of available arguments.

## Models

The `models/ContextModel.py` file defines the `ContextModel` class, which seems to be the core model for this project. It handles vision model integration, memory creation, and multi-index retrieval mechanisms.

## Utilities

The `utils.py` file contains helper functions for:
- Loading vision models (`get_vision_model`)
- Calculating metrics (`get_metrics`, `pearson_correlation`, `get_clip_metrics`)
- Setting random seeds (`set_random_seed`)
- Counting model parameters (`count_trainable_parameters`, `count_all_parameters`)
- Dataset handling (`DownstreamDataset`)

## Data

Data is expected to be located in the `./data/` directory, structured by dataset and data type (e.g., `data/Shanghai/downstream/Shanghai_pop_indicators.csv`). Image files are expected in `data/<dataset_name>/images/`.
