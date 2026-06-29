import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import warnings

# Suppress minor warnings for a clean terminal output
warnings.filterwarnings("ignore")

print("🧠 Initializing XGBoost Poisson Regression Engine...")

try:
    # 1. Load the training data
    df = pd.read_csv("data/training_data.csv")
    
    # 🔥 THE FIX: Drop future unplayed matches where scores are blank (NaN)
    df = df.dropna(subset=['home_score', 'away_score'])
    
    # 2. Define our Features (X) and Targets (y)
    X = df.drop(columns=['home_team', 'away_team', 'home_score', 'away_score'])
    y_home = df['home_score']
    y_away = df['away_score']
    
    # 3. Split into Training (80%) and Testing (20%) sets
    X_train, X_test, y_home_train, y_home_test, y_away_train, y_away_test = train_test_split(
        X, y_home, y_away, test_size=0.2, random_state=42
    )
    
    # 4. Configure the XGBoost Models for Poisson (xG) Prediction
    print("⚡ Training Home & Away xG Models...")
    
    model_home = xgb.XGBRegressor(
        objective='count:poisson', 
        n_estimators=100, 
        learning_rate=0.05, 
        max_depth=3
    )
    
    model_away = xgb.XGBRegressor(
        objective='count:poisson', 
        n_estimators=100, 
        learning_rate=0.05, 
        max_depth=3
    )
    
    # Train the models
    model_home.fit(X_train, y_home_train)
    model_away.fit(X_train, y_away_train)
    
    # 5. Evaluate the Models
    home_preds = model_home.predict(X_test)
    away_preds = model_away.predict(X_test)
    
    home_mae = mean_absolute_error(y_home_test, home_preds)
    away_mae = mean_absolute_error(y_away_test, away_preds)
    
    print("\n📊 Model Calibration Results:")
    print(f"Home xG Mean Absolute Error: {home_mae:.4f} goals")
    print(f"Away xG Mean Absolute Error: {away_mae:.4f} goals")
    print("(An error around 0.8 - 1.2 is excellent for sports analytics!)")
    
    # 6. Save the AI Brains to Disk
    model_home.save_model("data/model_home.json")
    model_away.save_model("data/model_away.json")
    
    print("\n✅ AI successfully trained and saved to 'data/model_home.json' and 'data/model_away.json'!")

except Exception as e:
    print(f"❌ Error during training: {e}")