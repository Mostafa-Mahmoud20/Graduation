
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

def create_features(residuals, component_ids):
    df = pd.DataFrame({
        'Component': component_ids.flatten(),
        'residual': residuals.flatten()
    })

    lags = [i for i in range(1, 45)]
    for lag in lags:
        df[f'residual_lag{lag}'] = (
            df.groupby('Component')['residual']
              .shift(lag)
        )

    df['residual_rolling_mean7'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).rolling(7).mean())
    )
    
    df['residual_rolling_mean14'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).rolling(14).mean())
    )
    df['residual_rolling_mean30'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).rolling(30).mean())
    )
    
    df['residual_std7'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).rolling(7).std())
    )

    df['residual_std14'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).rolling(14).std())
    )

    df['residual_std30'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).rolling(30).std())
    )

    df['residual_ewm7'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).ewm(span=7).mean())
    )

    df['residual_ewm14'] = (
        df.groupby('Component')['residual']
          .transform(lambda x: x.shift(1).ewm(span=14).mean())
    )

    df['residual_ewm30'] = (
        df.groupby('Component')['residual']
          .transform(lambda x: x.shift(1).ewm(span=30).mean())
    )

    df['residual_min7'] = (
    df.groupby('Component')['residual']
      .transform(lambda x: x.shift(1).rolling(7).min())
    )

    df['residual_max7'] = (
        df.groupby('Component')['residual']
          .transform(lambda x: x.shift(1).rolling(7).max())
    )

    df['residual_change_ratio'] = (
    df['residual_lag1'] /
    (df['residual_lag7'] + 1e-8)
    )


    return df

def run_xgboost(residuals, component_train, future_days = 7):
    df_features = create_features(residuals, component_train).fillna(0)
    X_xgboost = df_features.drop(columns=['residual'])
    y_xgboost = residuals.flatten()

    xgboost = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
    
    xgboost.fit(X_xgboost, y_xgboost)
    predictions_xgboost = xgboost.predict(X_xgboost)
    
    def is_flat_window_xgboost(values, tol=1e-6):
        arr = np.array(values, dtype=float)
        return np.var(arr) < tol

    

    future_residual_preds = {}

    component_history_residuals = {}

    for component in np.unique(component_train):

        component = int(component)

        component_history_residuals[component] = list(
            residuals[component_train.flatten() == component].flatten()
        )


    for component in np.unique(component_train):

        history = component_history_residuals[component].copy()

        preds = []

        for _ in range(future_days):

            if is_flat_window_xgboost(history):

                flat_value = history[-1]
                preds.append(flat_value)
                history.append(flat_value)
                continue

            df_feat = create_features(
                np.array(history, dtype=float),
                np.full(len(history), component, dtype=int)
            ).fillna(0)

            X_input = df_feat.iloc[-1:].drop(columns=['residual'])

            X_input = X_input.reindex(
                columns=xgboost.feature_names_in_,
                fill_value=0
            )

            pred_residual = xgboost.predict(X_input)[0]

            
            preds.append(pred_residual)

            history.append(float(pred_residual))

        future_residual_preds[component] = preds

    for component in future_residual_preds:
        future_residual_preds[component] = [
            round(v, 8) for v in future_residual_preds[component]
        ]

    return future_residual_preds



