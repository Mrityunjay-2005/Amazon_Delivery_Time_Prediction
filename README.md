<p align="center">
  <img src="docs/project-banner.svg" width="960" alt="Delivery Time Prediction · Regression for e-commerce deliveries">
</p>

# Delivery Time Prediction

Estimate e-commerce delivery time from route distance, weather, traffic, vehicle type, and delivery agent information.

## Explore the project

- [Modeling notebook](Amazon_Delivery_Time_Prediction.ipynb) — data cleaning, feature engineering, exploratory analysis, and regression model comparison.
- [Project report](Amazon_Delivery_Time_Report.pdf) — project methodology and results. The original project summary reports Random Forest as the strongest model tested, with an R² of approximately 0.81.
- [Streamlit app](app.py) — prediction form and local SQLite prediction history.
- [Dataset](amazon_delivery.csv) — input for the notebook.

The app loads `best_delivery_model.pkl` from the working directory. Supply a compatible trained artifact before making predictions. Start with the notebook or report for a walkthrough using the files included here.

## Review the workflow

Start with the trip features and regression comparison in the notebook. Use the report for the results, then explore the Streamlit form to see how a prediction is entered and recorded.
