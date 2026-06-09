import numpy as np
import pandas as pd

def final_pred(df, future_predictions, future_residual_preds, price_scaler):
    final_future_predictions = {}

    for component in future_predictions.keys():

        lstm_preds = np.array(future_predictions[component])
        residual_preds = np.array(future_residual_preds[component])

        final_preds = lstm_preds + residual_preds

        final_future_predictions[component] = final_preds.tolist()
    
    final_future_real = {}

    for component, preds in final_future_predictions.items():

        preds_real = price_scaler.inverse_transform(
            np.array(preds).reshape(-1, 1)
        ).flatten()

        final_future_real[component] = preds_real
    

    future_rows = []

    for component_id, preds in final_future_real.items():

        df_cpu = df[df['Component_ID_enc'] == component_id].sort_values('Timestamp')

        last_date = df_cpu['Timestamp'].max()

        component_name = df_cpu['Component'].iloc[0]

        for i, pred in enumerate(preds, start=1):

            future_rows.append({
                "Component_ID_enc": component_id,
                "Component": component_name,
                "Timestamp": last_date + pd.Timedelta(days=i),
                "Price": pred   
            })
    future_df = pd.DataFrame(future_rows)

    full_df = pd.concat([df, future_df], ignore_index=True)

    full_df = full_df.sort_values(
        ["Component_ID_enc", "Timestamp"]
    ).reset_index(drop=True).drop(columns=['Price_scaled', 'Component_ID_enc'])


    full_df['Price'] = full_df['Price'].apply(int)
    return full_df

