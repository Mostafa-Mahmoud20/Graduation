from data_loader import load_data
from preprocessing import preprocess_data
from lstm_model import *
from xgboost_model import *
from final_prediction import *
from json_export import export_json



def main():
    df = load_data(r'C:\Users\Infotech\Desktop\Graduation\Core Details\prices\Core_Video Cards.json')
    df, price_scaler = preprocess_data(df)
    num_components = df['Component_ID_enc'].nunique()
    residuals, component_train,future_predictions = build_lstm_model(df, num_components, price_scaler)
    future_residual_preds = run_xgboost(residuals, component_train)   
    full_df = final_pred(df, future_predictions, future_residual_preds, price_scaler)
    export_json(full_df, r'C:\Users\Infotech\Desktop\Graduation\Predictions\Core_Video Cards.json') 




    
if __name__ == "__main__":
    main()