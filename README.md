# RACE Reading Comprehension & Quiz Generation System

## Setup
pip install -r requirements.txt

## Run preprocessing (required before training)
python3 -m src.preprocessing

## Train Model A
python3 -m src.model_a_train

## Train Model B
python3 -m src.model_b_train

## Run evaluation
python3 -m src.evaluate

## Launch UI
streamlit run ui/app.py

## Run tests
pytest tests/ -v
