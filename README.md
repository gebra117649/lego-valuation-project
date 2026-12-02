# Secondary Market Investment Valuation & Retail Pricing System for LEGO Sets

## Project Overview
Predictive analytics machine learning system (Ironhack Capstone - Track A) designed to identify undervalued LEGO sets at retail and forecast post-retirement secondary market appreciation (ROI).

## Project Structure
- data/raw/ - Original immutable datasets (Rebrickable, Brickset/Kaggle)
- data/clean/ - Cleaned and merged analytical datasets
- notebooks/ - Exploratory Data Analysis (EDA), feature engineering, and model training
- figures/ - Exported visualizations for reporting
- models/ - Serialized machine learning models
- pipelines/ - Serialized preprocessing pipelines
- app/ - Streamlit interactive valuation and What-If simulator application
- slides/ - Final project presentation deck

## Environment Setup
This project uses uv for dependency management (Python 3.12): uv sync --locked
