# Step 12: Advanced model with headshots, weapons, damage, mode, map
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv('Cod_cwl_data_clean.csv', low_memory=False)

# Advanced features
features = ['kills', 'deaths', '+/-', 'k/d', 'score', 'headshots', 'damage dealt']
df['headshots'] = pd.to_numeric(df['headshots'], errors='coerce').fillna(0)
df['damage dealt'] = pd.to_numeric(df['damage dealt'], errors='coerce').fillna(0)

# Encode categorical
le_mode = LabelEncoder()
le_map = LabelEncoder()
le_weapon = LabelEncoder()

df['mode_encoded'] = le_mode.fit_transform(df['mode'].fillna('unknown'))
df['map_encoded'] = le_map.fit_transform(df['map'].fillna('unknown'))
if 'fave weapon' in df.columns:
    df['weapon_encoded'] = le_weapon.fit_transform(df['fave weapon'].fillna('unknown'))
    features += ['weapon_encoded']
features += ['mode_encoded', 'map_encoded']

X = df[features].fillna(0)
y = (df['win?'] == 'W').astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(random_state=42, max_iter=2000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f" Advanced Model Accuracy: {accuracy_score(y_test, y_pred):.1%}")

print("\nTop 10 Feature Importance:")
coefs = pd.DataFrame({'feature': features, 'coef': model.coef_[0]}).sort_values('coef', key=abs, ascending=False)
print(coefs.head(10))

# Save model + encoders
joblib.dump(model, 'advanced_model.pkl')
joblib.dump({'mode': le_mode, 'map': le_map, 'weapon': le_weapon}, 'encoders.pkl')
print("\n Advanced model + encoders saved!")
