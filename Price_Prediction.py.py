#!/usr/bin/env python
# coding: utf-8

# In[1]:


# imports and settings
import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, KBinsDiscretizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import joblib
import xgboost as xgb
RANDOM_STATE = 42
get_ipython().run_line_magic('matplotlib', 'inline')
sns.set(style="whitegrid")


# In[2]:


#  Read data
# Replace path with your training CSV
df = pd.read_csv("train.csv")
print("Rows, cols:", df.shape)
df.head()


# In[3]:


# Quick data overview & missing counts
display(df.info())
display(df.describe(include='all').T)
print("Missing values:\n", df.isnull().sum())


# In[4]:


# data cleaning & feature engineering (function)
def clean_and_engineer(df):
    df = df.copy()
    # Normalize Item_Fat_Content
    if 'Item_Fat_Content' in df.columns:
        df['Item_Fat_Content'] = df['Item_Fat_Content'].astype(str).str.strip().str.lower()
        df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({
            'lf':'low fat', 'lowfat':'low fat', 'low fat':'low fat', 'reg':'regular'
        })
        # Title case
        df['Item_Fat_Content'] = df['Item_Fat_Content'].str.title()
    
    # Item_Visibility: treat 0 as missing
    if 'Item_Visibility' in df.columns:
        df.loc[df['Item_Visibility'] == 0, 'Item_Visibility'] = np.nan
    
    # Item_Weight: fill by median weight per Item_Identifier
    if 'Item_Weight' in df.columns and 'Item_Identifier' in df.columns:
        df['Item_Weight'] = df.groupby('Item_Identifier')['Item_Weight'] \
                              .transform(lambda x: x.fillna(x.median()))
        # still if NaN, fill with overall median
        df['Item_Weight'] = df['Item_Weight'].fillna(df['Item_Weight'].median())
    
    # Outlet_Size: fill by mode of Outlet_Type, then global mode
    if 'Outlet_Size' in df.columns and 'Outlet_Type' in df.columns:
        mode_map = df.groupby('Outlet_Type')['Outlet_Size'] \
                     .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
        def fill_outlet_size(row):
            if pd.isna(row['Outlet_Size']):
                return mode_map.get(row['Outlet_Type'], np.nan)
            return row['Outlet_Size']
        df['Outlet_Size'] = df.apply(fill_outlet_size, axis=1)
        df['Outlet_Size'] = df['Outlet_Size'].fillna(df['Outlet_Size'].mode().iloc[0])
    
    # Feature: Item_Category from Item_Identifier
    if 'Item_Identifier' in df.columns:
        df['Item_Category'] = df['Item_Identifier'].str[:2].map({
            'FD':'Food', 'DR':'Drinks', 'NC':'Non-Consumable'
        }).fillna('Other')
        # For non-consumables, set fat content to Non-Edible if column exists
        if 'Item_Fat_Content' in df.columns:
            df.loc[df['Item_Category']=='Non-Consumable', 'Item_Fat_Content'] = 'Non-Edible'
    
    # Feature: Outlet_Age
    if 'Outlet_Establishment_Year' in df.columns:
        df['Outlet_Age'] = 2020 - df['Outlet_Establishment_Year']
    
    # Feature: price per unit (if weight exists)
    if set(['Item_MRP','Item_Weight']).issubset(df.columns):
        # avoid division by zero
        df['Price_Per_Unit'] = df['Item_MRP'] / (df['Item_Weight'].replace(0, np.nan))
        df['Price_Per_Unit'] = df['Price_Per_Unit'].fillna(df['Price_Per_Unit'].median())
    
    # Binning MRP (useful categorical)
    if 'Item_MRP' in df.columns:
        # 4 bins quantile
        df['MRP_Bin'] = pd.qcut(df['Item_MRP'], q=4, labels=False, duplicates='drop')
    
    # Interaction feature (MRP * Outlet_Age)
    if set(['Item_MRP','Outlet_Age']).issubset(df.columns):
        df['MRP_x_OutletAge'] = df['Item_MRP'] * df['Outlet_Age']
    
    return df

# Apply to dataset
df = clean_and_engineer(df)
df.head()


# In[ ]:





# In[5]:


#Check missing values after cleaning
print("Missing after cleaning:\n", df.isnull().sum())


# In[6]:


df["Item_Visibility"] = df["Item_Visibility"].fillna(df["Item_Visibility"].median())
df['MRP_Visibility'] = df['Item_MRP'] * df['Item_Visibility']
df['MRPBin_OutletType'] = df['MRP_Bin'].astype(str) + "_" + df['Outlet_Type']


# In[7]:


# Encode the above
df = pd.get_dummies(df, columns=['MRPBin_OutletType'], drop_first=True)


# In[8]:


# Log transform skewed variable
df['Item_Visibility_Log'] = np.log1p(df['Item_Visibility'])

# Interaction: Outlet Age * Item MRP
df['OutletAge_MRP'] = df['Outlet_Age'] * df['Item_MRP']


# In[9]:


# Fill missing Item_Visibility with median
df["Item_Visibility"] = df["Item_Visibility"].fillna(df["Item_Visibility"].median())

# Verify
print("Missing after cleaning:\n", df.isnull().sum())


# In[10]:


# Split train/validation (hold-out) BEFORE encoding/tuning
# We'll keep a test set to evaluate final model's generalization.
TARGET = 'Item_Outlet_Sales'
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found in data.")

X = df.drop(columns=[TARGET])
y = df[TARGET].copy()

X_train, X_hold, y_train, y_hold = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print("Train shape:", X_train.shape, "Hold-out shape:", X_hold.shape)


# In[11]:


# Log-transform the target to reduce skew (train target only)
y_train_log = np.log1p(y_train)
# We'll evaluate by inverse-transforming predictions later with np.expm1


# In[12]:


# Prepare preprocessing pipelines (numeric & categorical)
# Identify numeric and categorical features from X_train
numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

# Optionally drop identifiers that do not carry predictive info
# e.g., Item_Identifier and Outlet_Identifier are IDs; you can drop or encode them.
drop_cols = []
for col in ['Item_Identifier', 'Outlet_Identifier']:
    if col in numeric_features: numeric_features.remove(col)
    if col in categorical_features: categorical_features.remove(col)
    if col in X_train.columns and col not in drop_cols:
        drop_cols.append(col)

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)
print("Dropped (IDs):", drop_cols)

# Numeric transformer: median imputation + standard scaling
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical transformer: most frequent impute + one-hot (sparse)
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, [c for c in numeric_features if c not in drop_cols]),
    ('cat', categorical_transformer, categorical_features)
], remainder='drop')


# In[13]:


# Build pipeline with XGBoost (note: we'll tune hyperparams)
xgb_model = xgb.XGBRegressor(objective='reg:squarederror', tree_method='hist', random_state=RANDOM_STATE, n_jobs=-1)

pipe = Pipeline(steps=[
    ('preproc', preprocessor),
    ('model', xgb_model)
])


# In[14]:


# Hyperparameter search (RandomizedSearchCV)
param_dist = {
    'model__n_estimators': [200, 400, 800],
    'model__max_depth': [3, 5, 7, 9],
    'model__learning_rate': [0.01, 0.03, 0.05, 0.1],
    'model__subsample': [0.6, 0.8, 1.0],
    'model__colsample_bytree': [0.6, 0.8, 1.0],
    'model__reg_alpha': [0, 0.5, 1.0],
    'model__reg_lambda': [1.0, 2.0, 5.0]
}

rs = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=param_dist,
    n_iter=30,
    scoring='neg_root_mean_squared_error',
    cv=5,
    verbose=1,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    return_train_score=True
)

# Fit RandomizedSearch on training data (with log-transformed target)
rs.fit(X_train.drop(columns=drop_cols, errors='ignore'), y_train_log)
print("Best params:", rs.best_params_)
print("Best CV RMSE (neg):", rs.best_score_)


# In[15]:


#  Inspect CV results (optional)
cvresults = pd.DataFrame(rs.cv_results_).sort_values('rank_test_score').head(10)
display(cvresults[['params','mean_test_score','std_test_score','mean_train_score','std_train_score']])



# In[16]:


# Evaluate best estimator on hold-out set (remember to inverse-transform)
best_pipe = rs.best_estimator_

# Prepare hold-out X (drop ID columns present in drop_cols)
X_hold_pre = X_hold.drop(columns=drop_cols, errors='ignore')

# predict log-target then inverse-transform
y_hold_pred_log = best_pipe.predict(X_hold_pre)
y_hold_pred = np.expm1(y_hold_pred_log)  # inverse of log1p

# True hold target
y_hold_true = y_hold.copy()

# Metrics on original scale
rmse = mean_squared_error(y_hold_true, y_hold_pred, squared=False)
mae = mean_absolute_error(y_hold_true, y_hold_pred)
r2 = r2_score(y_hold_true, y_hold_pred)

print(f"Hold-out RMSE: {rmse:.2f}")
print(f"Hold-out MAE: {mae:.2f}")
print(f"Hold-out R² : {r2:.3f}")


# In[17]:


# Cross-validated RMSE on training set (for final check)
# We run cross_val_score using the best pipeline; still predict on log target inside CV
cv_scores = cross_val_score(best_pipe, X_train.drop(columns=drop_cols, errors='ignore'), y_train_log,
                            scoring='neg_root_mean_squared_error', cv=5, n_jobs=-1)
print("CV RMSE (train, on log target) mean:", -cv_scores.mean(), "std:", cv_scores.std())
# Convert roughly to original scale is non-trivial; final hold-out above is authoritative.



# In[18]:


#  Feature importance (approximate mapping back to columns)
# We need the feature names after preprocessing:
preproc = best_pipe.named_steps['preproc']
# Get numeric feature names
num_cols_after = [c for c in numeric_features if c not in drop_cols]
num_features = num_cols_after

# Get onehot feature names
ohe = preproc.named_transformers_['cat'].named_steps['onehot']
cat_cols = categorical_features
ohe_feature_names = list(ohe.get_feature_names_out(cat_cols))

feature_names = num_features + ohe_feature_names

# Get importance from the XGBoost model
final_model = best_pipe.named_steps['model']
importances = final_model.feature_importances_

# Put into DataFrame and plot top features
fi = pd.DataFrame({'feature': feature_names, 'importance': importances})
fi = fi.sort_values('importance', ascending=False).head(25)

plt.figure(figsize=(8,10))
sns.barplot(x='importance', y='feature', data=fi)
plt.title("Top 25 Feature Importances (XGBoost)")
plt.tight_layout()
plt.show()


# In[19]:


#  Save the pipeline for later use
os.makedirs('artifacts', exist_ok=True)
joblib.dump(best_pipe, 'artifacts/bigmart_xgb_best_pipeline.joblib')
print("Saved pipeline to artifacts/bigmart_xgb_best_pipeline.joblib")


# In[20]:


df_test = pd.read_csv("test.csv")
print("Rows, cols:", df_test.shape)
df_test.head()


# In[21]:


df = df_test


# In[22]:


# Smart data cleaning & feature engineering (function)
def clean_and_engineer(df):
    df = df.copy()
    # Normalize Item_Fat_Content
    if 'Item_Fat_Content' in df.columns:
        df['Item_Fat_Content'] = df['Item_Fat_Content'].astype(str).str.strip().str.lower()
        df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({
            'lf':'low fat', 'lowfat':'low fat', 'low fat':'low fat', 'reg':'regular'
        })
        # Title case
        df['Item_Fat_Content'] = df['Item_Fat_Content'].str.title()
    
    # Item_Visibility: treat 0 as missing
    if 'Item_Visibility' in df.columns:
        df.loc[df['Item_Visibility'] == 0, 'Item_Visibility'] = np.nan
    
    # Item_Weight: fill by median weight per Item_Identifier
    if 'Item_Weight' in df.columns and 'Item_Identifier' in df.columns:
        df['Item_Weight'] = df.groupby('Item_Identifier')['Item_Weight'] \
                              .transform(lambda x: x.fillna(x.median()))
        # still if NaN, fill with overall median
        df['Item_Weight'] = df['Item_Weight'].fillna(df['Item_Weight'].median())
    
    # Outlet_Size: fill by mode of Outlet_Type, then global mode
    if 'Outlet_Size' in df.columns and 'Outlet_Type' in df.columns:
        mode_map = df.groupby('Outlet_Type')['Outlet_Size'] \
                     .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
        def fill_outlet_size(row):
            if pd.isna(row['Outlet_Size']):
                return mode_map.get(row['Outlet_Type'], np.nan)
            return row['Outlet_Size']
        df['Outlet_Size'] = df.apply(fill_outlet_size, axis=1)
        df['Outlet_Size'] = df['Outlet_Size'].fillna(df['Outlet_Size'].mode().iloc[0])
    
    # Feature: Item_Category from Item_Identifier
    if 'Item_Identifier' in df.columns:
        df['Item_Category'] = df['Item_Identifier'].str[:2].map({
            'FD':'Food', 'DR':'Drinks', 'NC':'Non-Consumable'
        }).fillna('Other')
        # For non-consumables, set fat content to Non-Edible if column exists
        if 'Item_Fat_Content' in df.columns:
            df.loc[df['Item_Category']=='Non-Consumable', 'Item_Fat_Content'] = 'Non-Edible'
    
    # Feature: Outlet_Age
    if 'Outlet_Establishment_Year' in df.columns:
        df['Outlet_Age'] = 2020 - df['Outlet_Establishment_Year']
    
    # Feature: price per unit (if weight exists)
    if set(['Item_MRP','Item_Weight']).issubset(df.columns):
        # avoid division by zero
        df['Price_Per_Unit'] = df['Item_MRP'] / (df['Item_Weight'].replace(0, np.nan))
        df['Price_Per_Unit'] = df['Price_Per_Unit'].fillna(df['Price_Per_Unit'].median())
    
    # Binning MRP (useful categorical)
    if 'Item_MRP' in df.columns:
        # 4 bins quantile
        df['MRP_Bin'] = pd.qcut(df['Item_MRP'], q=4, labels=False, duplicates='drop')
    
    # Interaction feature (MRP * Outlet_Age)
    if set(['Item_MRP','Outlet_Age']).issubset(df.columns):
        df['MRP_x_OutletAge'] = df['Item_MRP'] * df['Outlet_Age']
    
    return df

# Apply to dataset
df = clean_and_engineer(df)
df.head()


# In[23]:


df["Item_Visibility"] = df["Item_Visibility"].fillna(df["Item_Visibility"].median())

df['MRP_Visibility'] = df['Item_MRP'] * df['Item_Visibility']
df['MRPBin_OutletType'] = df['MRP_Bin'].astype(str) + "_" + df['Outlet_Type']
# Encode the above
df = pd.get_dummies(df, columns=['MRPBin_OutletType'], drop_first=True)
# Log transform skewed variable
df['Item_Visibility_Log'] = np.log1p(df['Item_Visibility'])

# Interaction: Outlet Age * Item MRP
df['OutletAge_MRP'] = df['Outlet_Age'] * df['Item_MRP']
# Fill missing Item_Visibility with median
df["Item_Visibility"] = df["Item_Visibility"].fillna(df["Item_Visibility"].median())

# Verify
print("Missing after cleaning:\n", df.isnull().sum())


# In[24]:


#predict the test file
test_pred_log = best_pipe.predict(df)
test_pred = np.expm1(test_pred_log)
test_pred


# In[26]:


pred = pd.DataFrame(test_pred)


# In[30]:


submission = pd.DataFrame({
    "Item_Identifier": df["Item_Identifier"],
    "Outlet_Identifier": df["Outlet_Identifier"],
    "Item_Outlet_Sales": test_pred
})


# In[32]:


submission.to_csv("submission.csv")


# In[ ]:




