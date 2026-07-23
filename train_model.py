import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("movies.csv")

# -------------------------
# Target Variable
# -------------------------

df["success"] = (df["revenue"] > df["budget"]).astype(int)

# -------------------------
# Features
# -------------------------

features = [
    "budget",
    "popularity",
    "runtime",
    "vote_average"
]

X = df[features]

y = df["success"]

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -------------------------
# Balance Dataset
# -------------------------

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

# -------------------------
# Random Forest Model
# -------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# -------------------------
# Save Model
# -------------------------

joblib.dump(model, "movie_model.pkl")

print("✅ Model trained and saved successfully!")