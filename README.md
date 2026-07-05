# AI-Based Smart Conveyor Belt Safety & Failure Prevention System

## Features
- XGBoost-based Failure Prediction
- Health Score Calculation
- Smart Safety Alerts
- Operational Health Radar
- Historical Trend Monitoring
- RAG-based AI Conveyor Assistant
- Local LLM Integration (LM Studio)

## Project Structure

app.py                 -> Main Streamlit Application
predictive_model.pkl   -> Trained XGBoost Model
ai4i2020_celsius.csv   -> Dataset
rag_setup.py           -> RAG Database Creation
faiss_index/           -> Vector Database
docs/CONVEY_MAIN.pdf   -> Knowledge Base
conveyor_history.csv   -> Prediction History

## Installation

pip install -r requirements_project.txt

## Run Application

python -m streamlit run app.py

## RAG Setup (if needed)

python rag_setup.py