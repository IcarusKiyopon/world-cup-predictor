# 🏆 Stochastic World Cup Prediction Engine

An advanced Machine Learning pipeline and Monte Carlo simulator designed to forecast international football tournament probabilities. 

Instead of relying on simple win/loss classification, this engine models football matches as stochastic, discrete events. It predicts **Expected Goals (xG)** using **Poisson Regression** and runs **10,000 randomized bracket simulations** to calculate the mathematical probability of a nation winning the World Cup.

## 🧠 System Architecture

This project is broken down into three distinct modules:

1. **Data Engineering & Entity Resolution (`build_features.py`)**
   * Merges EA Sports FC 24 tactical squad attributes (overall, attack, midfield, defense, prestige) with historical international Elo ratings.
   * Executes programmatic entity resolution to map mismatched country names across differing datasets.
   * *Note: Due to EA FC 24 licensing restrictions, non-licensed federations (e.g., Brazil) are programmatically filtered out of the master feature matrix to prevent NaN-induced model failure.*

2. **XGBoost Poisson Regression (`train_model.py`)**
   * Trains dual `XGBRegressor` models on 600+ modern international fixtures (2015-Present).
   * Configured with `objective='count:poisson'` to predict the exact $\lambda$ (Expected Goals) for both home and away teams.
   * Achieved highly calibrated **Mean Absolute Errors (MAE) of ~0.86 - 0.95**.

3. **Monte Carlo Tournament Simulator (`run_simulation.py`)**
   * Dynamically seeds a Top 16 knockout bracket based on current international Elo ratings.
   * Samples actual match goals from independent Poisson distributions using the predicted xG.
   * Executes 10,000 alternate-universe bracket simulations to resolve stochastic variance and output final win probabilities.

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Machine Learning:** XGBoost (`xgboost`), Scikit-Learn
* **Data Manipulation:** Pandas, NumPy
* **Mathematics:** SciPy (Poisson distributions)

## 🚀 How to Run Locally

Because the raw datasets (historical matches, EA FC 24 player/team databases) exceed GitHub's 100MB file limit, they are excluded via `.gitignore`. 

To run this pipeline on your local machine:

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/IcarusKiyopon/world-cup-predictor.git](https://github.com/IcarusKiyopon/world-cup-predictor.git)
   cd world-cup-predictor
2. Install dependencies:
    pip install pandas xgboost scikit-learn numpy

3. Provision the Data:

    Create a /data folder in the root directory.

    Add results.csv (Historical Match Data), eloratings.csv, and EA FC 24 male_teams.csv.

4. Execute the Pipeline:

    python build_features.py       # Builds the master feature matrix
    python create_training_data.py # Generates the ML training set
    python train_model.py          # Trains and saves the XGBoost models
    python run_simulation.py       # Runs the 10,000 Monte Carlo iterations
    📊 Sample Output (10,000 Iterations)
    
    🌍 FINAL TOURNAMENT WIN PROBABILITIES:
    - France: 20.18%
    - Spain: 14.99%
    - Portugal: 12.96%
    - Argentina: 11.52%
    - Netherlands: 8.85%