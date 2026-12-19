
# PawPrint AI

Deep learning for visual breed identification of mixed-breed and rescue cats and dogs.

## Overview

PawPrint AI is a computer vision research project that investigates how deep learning models trained on known pet breeds generalize to animals with unknown or mixed ancestry. The system provides species identification, ranked visual breed predictions, uncertainty indicators, and Grad-CAM explanations.

## Models

- Fully connected neural network baseline
- Custom convolutional neural network
- Pretrained ResNet18 with a frozen backbone
- Partially fine-tuned ResNet18

## Datasets

- Oxford-IIIT Pet Dataset: https://www.robots.ox.ac.uk/~vgg/data/pets/
- University of Florida Dog Breed Identification Study: https://sheltermedicine.vetmed.ufl.edu/research/current-studies/dog-breed-identification/dog-breed-dna-and-survey-results/

The Oxford-IIIT Pet dataset is downloaded automatically. External DNA-labeled images must be obtained and annotated separately, subject to appropriate usage permissions.

## Installation

Requires Python 3.11 or 3.12 and uv.

Run `uv sync` to install project dependencies.

## Data Preparation

Run `uv run python -m src.data`.

For exploratory data analysis, run `uv run python -m src.eda`.

## Model Training

Run the following commands:

- `uv run python -m src.train --model mlp --epochs 15`
- `uv run python -m src.train --model cnn --epochs 25`
- `uv run python -m src.train --model resnet_frozen --epochs 12`
- `uv run python -m src.train --model resnet_finetune --epochs 15 --lr 0.0003 --init-checkpoint checkpoints/resnet_frozen.pt`

## Evaluation

Run `uv run python -m src.evaluate --split val` for validation-based model selection.

After finalizing experiments, run `uv run python -m src.evaluate --split test`.

## Web Application

Run `uv run streamlit run app.py` and open http://localhost:8501.

At least one trained model checkpoint must be available in the checkpoints directory.

## Testing

Run `uv run python -m pytest tests -v`.

## Limitations

This application predicts visual resemblance to known breed categories. Model scores do not represent genetic ancestry percentages, and prediction uncertainty does not establish that an animal is mixed-breed. DNA-based evaluation is limited by dataset accessibility and breed vocabulary coverage.

