# Mutual Funds ML Pipeline
**Author:** Conor Weekes  

## Project Overview

This project was completed as part of the Data Handling and Infrastructure for AI module at SETU.

The aim is to predict mutual fund returns for Q1 2021 using historical annual returns. The project covers data storage, preprocessing, model training, experiment tracking, inference and continuous training.

## Technologies Used

- Python
- Google Colab
- Google Cloud Storage (GCS)
- pandas and scikit-learn
- PyTorch
- MLflow
- FastAPI
- Locust
- GitHub Actions

## Project Structure

| Milestone | Description | Notebooks | Report |
|---|---|---|---|
| Milestone 1 | Data storage and data splitting | [Notebooks](./M1%20Notebooks/) | [Report](./milestones/M1.md) |
| Milestone 2 | Data analysis and preprocessing | [Notebooks](./M2%20Notebooks/) | [Report](./milestones/M2.md) |
| Milestone 3 | Model training and experiment tracking | [Notebooks](./M3%20Notebooks/) | [Report](./milestones/M3.md) |
| Milestone 4 | Model serving, load testing and continuous training | [Notebooks](./M4%20Notebooks/) | Final report |

## Reproducing the Project

1. Download the original dataset from Kaggle or GCS.
2. Upload the dataset to Google Cloud Storage if required.
3. Open the notebooks in Google Colab.
4. Configure Google Cloud authentication and the required bucket paths.
5. Run the notebooks in milestone order.

Within Milestone 4, run the five notebooks in numerical order.

The required libraries are listed in the requirements files and installation cells within the notebooks.

## Data and Saved Results

- [Original Kaggle dataset](https://www.kaggle.com/datasets/stefanoleone992/mutual-funds-and-etfs)
- [Original CSV in GCS](https://storage.googleapis.com/conor-weekes-data-20084449/raw/MutualFunds.csv)
- [Milestone 3 results](https://storage.googleapis.com/conor-weekes-data-20084449/milestone3/latest_results.zip)
- [Milestone 4 API package](https://storage.googleapis.com/conor-weekes-data-20084449/milestone4/lab10_serving.zip)
- [Milestone 4 MLflow evidence](https://storage.googleapis.com/conor-weekes-data-20084449/milestone4/mlflow_evidence.zip)
- [Continuous training results and MLflow archive](https://storage.googleapis.com/conor-weekes-data-20084449/milestone4/week12/20261213T133109Z/milestone4_week12_results.zip)

## GitHub Actions

Continuous integration (CI) runs the automated API tests when changes are pushed to the main branch.

Continuous training (CT) runs every Monday at 03:17 UTC and checks whether retraining is required.

Both workflows can also be started manually.

To reproduce the automation, Google Cloud permissions, the required input files in GCS and the following repository variables must be configured:

- GCP_WIF_PROVIDER
- GCP_SERVICE_ACCOUNT
- W12_CI_ROOT

The workflow files are stored in `.github/workflows/`.

## Limitations

This project was developed for educational purposes and is not intended to provide investment advice.
