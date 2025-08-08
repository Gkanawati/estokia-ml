from fastapi import FastAPI
from pydantic import BaseModel
from datetime import datetime, timedelta
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

app = FastAPI()

class Sale(BaseModel):
    product_id: int
    quantity: int
    date: str  # YYYY-MM-DD

class PredictRequest(BaseModel):
    product_id: int
    current_stock: int
    sales_history: list[Sale]

@app.get("/health")
def health():
    return {"ok": True, "service": "ml", "ts": datetime.utcnow().isoformat()}

@app.post("/predict")
def predict(req: PredictRequest):
    if len(req.sales_history) == 0:
        return {"error": "No sales history."}

    df = pd.DataFrame([s.dict() for s in req.sales_history])
    df['date'] = pd.to_datetime(df['date'])
    daily = df.groupby('date')['quantity'].sum().reset_index().sort_values('date')

    # média dos últimos 7 dias
    window = min(7, len(daily))
    avg_daily = daily.tail(window)['quantity'].mean()

    # regressão linear leve para tendência
    if len(daily) >= 2:
        X = np.arange(len(daily)).reshape(-1, 1)
        y = daily['quantity'].values
        model = LinearRegression().fit(X, y)
        slope = model.coef_[0]
        adjusted = max(0.0, avg_daily + slope * 0.3)
    else:
        adjusted = avg_daily

    if adjusted <= 0:
        return {"product_id": req.product_id, "avg_daily_sales": 0, "days_until_stock_out": None}

    days = int(np.ceil(req.current_stock / adjusted))
    restock_date = (datetime.utcnow() + timedelta(days=days)).strftime('%Y-%m-%d')

    return {
        "product_id": req.product_id,
        "avg_daily_sales": round(float(adjusted), 2),
        "current_stock": req.current_stock,
        "days_until_stock_out": days,
        "suggested_restock_date": restock_date
    }
