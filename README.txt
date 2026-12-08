XYZ ROUTE & RATE - WEB APP
==========================

FILES (upload ALL of these to GitHub, keeping the .streamlit folder)
  app.py                  The web page: step-by-step questions + How it works tab
  find_warehouse.py       Picks the warehouse (Person 1)  - do not edit
  warehouse_lookup.csv    Data for find_warehouse.py      - keep in the same folder
  pricing.py              Predicts the FedEx charge (Person 2 - PLACEHOLDER until their model goes in)
  requirements.txt        What Streamlit Cloud installs
  .streamlit/config.toml  The app's colors

BEFORE UPLOADING
  Open app.py and fill in the 3 lines near the top:
    TEAM_NAME = "Team [Name]"
    MEMBERS = ["[Person 1]", "[Person 2]", "[Person 3]"]
    COURSE = "BAT 3305 · Fall 2026"

FOR PERSON 2
  Put your model inside predict_charge() in pricing.py (keep the name and inputs)
  and set IS_PLACEHOLDER = False. Add any model file to this folder and any
  libraries (scikit-learn, xgboost, joblib...) to requirements.txt.

RUN IT ON YOUR COMPUTER
  pip install -r requirements.txt
  streamlit run app.py
