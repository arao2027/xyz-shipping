XYZ ROUTE & RATE - BAT 3305 Final Project (Fall 2026)
Arya Rao · Matthew Muhlbauer · Marc Sonnier
======================================================

Live app: https://xyz-route-and-rate.streamlit.app/

WHAT'S IN THIS REPOSITORY
  app.py                       The web app (Tasks 3 & 4)
  find_warehouse.py            Task 1: picks San Antonio or Fullerton for any US ZIP
  warehouse_lookup.csv         Task 1 lookup table (43,191 ZIPs: zones and miles from each warehouse)
  predict_shipping_cost.py     Task 2: predicts the FedEx charge (LightGBM + XGBoost + CatBoost ensemble)
  model_part1/2/3.joblib       Task 2 trained model, split into 3 files to fit GitHub's 25 MB limit
                               (predict_shipping_cost.py joins them automatically)
  pricing.py                   Connects the app to the Task 2 model
  requirements.txt             Python libraries needed
  .streamlit/config.toml       App colors
  Job1_Results.xlsx            Task 1 results (Summary, Packages, Decisions, ZIP Lookup)
  C1_E66_v4_super_ens_lognorm.csv  Task 2 predictions for the 2,807 test packages (17.16% test MAPE)

SETUP (once)
  pip install -r requirements.txt

RUN THE APP
  streamlit run app.py
  (opens at http://localhost:8501)

TASK 2: PREDICT SHIPPING CHARGES FOR A FILE
  python predict_shipping_cost.py --csv test.csv --out predictions.csv
  The CSV uses the same columns as the original data file (Shipping Zip, Ship Via,
  Weight, Box Length/Width/Height, Item, Tracking Number, etc.). The output adds
  a predicted_cost column (expected FedEx charge in $) for every row.

  One package from the command line:
  python predict_shipping_cost.py --zip 98445 --service "FedEx Ground" --weight 5 --dims 36x8x8

TASK 1: WAREHOUSE FOR ONE ZIP
  python find_warehouse.py 98445
