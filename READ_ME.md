# Churn Prediction API

A simple machine learning API that predicts customer churn from customer account data.

This project demonstrates an end-to-end ML workflow:
- model development in Jupyter Notebook
- training and evaluation with scikit-learn
- model artifact saving
- serving predictions through a FastAPI app

## Project Structure
```bash
churn-api/
├── app.py
├── requirements.txt
├── README.md
├── artifacts/
│   └── model.pkl
└── notebooks/
    └── churn_model_development.ipynb
```
## Features
- Predicts whether a customer is likely to churn
- FastAPI endpoint for inference
- Interactive API docs with Swagger UI
- Jupyter notebook showing model development and experimentation

## Tech Stack
- Python
- FastAPI
- scikit-learn
- pandas
- NumPy
- MLflow
- Jupyter Notebook

## How to Run

### Clone Repo
```bash
git clone https://github.com/Josh-Swan/churn-api-demo.git
cd churn-api
```
### Install Dependencies
```bash
pip install -r requirements.txt
```
### Start the server
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
### Open the API Docs
Open this in your browser http://localhost:8000/docs

### Example request
- Select /predict
- Try it now

### Or using curl
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"rows":[[45,6749.49,0,5.88,14]]}'
```

### Example response:
```bash
{
  "threshold": 0.3,
  "probabilities": [
    0.9649716056375549
  ],
  "predictions": [
    1
  ],
  "pred_description": "CHURN"
}
```