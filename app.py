from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import yfinance as yf
import requests

app = FastAPI(title="BRAHMOS Live Broker F&O Screener")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def serve_home():
    return FileResponse("index.html")

class ScanConfig(BaseModel):
    broker_name: str = "FALLBACK"
    api_key: str = ""
    access_token: str = ""
    min_price: float = 0.0
    max_price: float = 1000000.0
    risk_per_trade: float = 250.0

ALL_FNO_STOCKS = [
    ("AARTIIND.NS", "CHEMICALS"), ("ABB.NS", "CAPITAL GOODS"), ("ABCAPITAL.NS", "FINANCE"),
    ("ABFRL.NS", "RETAIL"), ("ACC.NS", "CEMENT"), ("ADANIENT.NS", "INFRA"),
    ("ADANIPORTS.NS", "INFRA"), ("ALKEM.NS", "PHARMA"), ("AMBUJACEM.NS", "CEMENT"),
    ("ANGELONE.NS", "FINANCE"), ("APOLLOHOSP.NS", "HEALTHCARE"), ("APOLLOTYRE.NS", "AUTO"),
    ("ASHOKLEY.NS", "AUTO"), ("ASIANPAINT.NS", "CONSUMER"), ("ASTRAL.NS", "CAPITAL GOODS"),
    ("AUBANK.NS", "BANKING"), ("AUROPHARMA.NS", "PHARMA"), ("AXISBANK.NS", "BANKING"),
    ("BAJAJ-AUTO.NS", "AUTO"), ("BAJAJFINSV.NS", "FINANCE"), ("BAJFINANCE.NS", "FINANCE"),
    ("BALKRISIND.NS", "AUTO"), ("BANDHANBNK.NS", "BANKING"), ("BANKBARODA.NS", "BANKING"),
    ("BATAINDIA.NS", "CONSUMER"), ("BEL.NS", "DEFENCE"), ("BERGEPAINT.NS", "CONSUMER"),
    ("BHARATFORG.NS", "AUTO"), ("BHARTIARTL.NS", "TELECOM"), ("BHEL.NS", "CAPITAL GOODS"),
    ("BIOCON.NS", "PHARMA"), ("BOSCHLTD.NS", "AUTO"), ("BPCL.NS", "OIL & GAS"),
    ("BRITANNIA.NS", "FMCG"), ("BSE.NS", "FINANCE"), ("BSOFT.NS", "IT"),
    ("CAMS.NS", "FINANCE"), ("CANBK.NS", "BANKING"), ("CANFINHOME.NS", "FINANCE"),
    ("CDSL.NS", "FINANCE"), ("CGPOWER.NS", "CAPITAL GOODS"), ("CHAMBLFERT.NS", "CHEMICALS"),
    ("CHOLAFIN.NS", "FINANCE"), ("CIPLA.NS", "PHARMA"), ("COALINDIA.NS", "METALS"),
    ("COFORGE.NS", "IT"), ("COLPAL.NS", "FMCG"), ("CONCOR.NS", "LOGISTICS"),
    ("COROMANDEL.NS", "CHEMICALS"), ("CROMPTON.NS", "CONSUMER"), ("CUB.NS", "BANKING"),
    ("CUMMINSIND.NS", "CAPITAL GOODS"), ("CYIENT.NS", "IT"), ("DABUR.NS", "FMCG"),
    ("DALBHARAT.NS", "CEMENT"), ("DEEPAKNTR.NS", "CHEMICALS"), ("DELHIVERY.NS", "LOGISTICS"),
    ("DIVISLAB.NS", "PHARMA"), ("DIXON.NS", "ELECTRONICS"), ("DLF.NS", "REALTY"),
    ("DRREDDY.NS", "PHARMA"), ("EICHERMOT.NS", "AUTO"), ("ESCORTS.NS", "AUTO"),
    ("EXIDEIND.NS", "AUTO"), ("FEDERALBNK.NS", "BANKING"), ("GAIL.NS", "OIL & GAS"),
    ("GLENMARK.NS", "PHARMA"), ("GMRAIRPORT.NS", "INFRA"), ("GNFC.NS", "CHEMICALS"),
    ("GODREJCP.NS", "FMCG"), ("GODREJPROP.NS", "REALTY"), ("GRANULES.NS", "PHARMA"),
    ("GRASIM.NS", "CEMENT"), ("GUJGASLTD.NS", "OIL & GAS"), ("HAL.NS", "DEFENCE"),
    ("HAVELLS.NS", "CONSUMER"), ("HCLTECH.NS", "IT"), ("HDFCAMC.NS", "FINANCE"),
    ("HDFCBANK.NS", "BANKING"), ("HDFCLIFE.NS", "INSURANCE"), ("HEROMOTOCO.NS", "AUTO"),
    ("HFCL.NS", "TELECOM"), ("HINDALCO.NS", "METALS"), ("HINDCOPPER.NS", "METALS"),
    ("HINDPETRO.NS", "OIL & GAS"), ("HINDUNILVR.NS", "FMCG"), ("HUDCO.NS", "FINANCE"),
    ("ICICIBANK.NS", "BANKING"), ("ICICIGI.NS", "INSURANCE"), ("ICICIPRULI.NS", "INSURANCE"),
    ("IDEA.NS", "TELECOM"), ("IDFCFIRSTB.NS", "BANKING"), ("IEX.NS", "POWER"),
    ("IGL.NS", "OIL & GAS"), ("INDHOTEL.NS", "HOSPITALITY"), ("INDIAMART.NS", "IT"),
    ("INDIANB.NS", "BANKING"), ("INDIGO.NS", "AVIATION"), ("INDUSINDBK.NS", "BANKING"),
    ("INDUSTOWER.NS", "TELECOM"), ("INFY.NS", "IT"), ("IOC.NS", "OIL & GAS"),
    ("IPCALAB.NS", "PHARMA"), ("IRB.NS", "INFRA"), ("IRCTC.NS", "RAILWAYS"),
    ("IRFC.NS", "FINANCE"), ("ITC.NS", "FMCG"), ("JINDALSTEL.NS", "METALS"),
    ("JIOFIN.NS", "FINANCE"), ("JKCEMENT.NS", "CEMENT"), ("JSL.NS", "METALS"),
    ("JSWENERGY.NS", "POWER"), ("JSWSTEEL.NS", "METALS"), ("JUBLFOOD.NS", "CONSUMER"),
    ("KALYANKJIL.NS", "CONSUMER"), ("KEI.NS", "CAPITAL GOODS"), ("KPITTECH.NS", "IT"),
    ("KOTAKBANK.NS", "BANKING"), ("LALPATHLAB.NS", "HEALTHCARE"), ("LAURUSLABS.NS", "PHARMA"),
    ("LICHSGFIN.NS", "FINANCE"), ("LICI.NS", "INSURANCE"), ("LODHA.NS", "REALTY"),
    ("LT.NS", "INFRA"), ("LTF.NS", "FINANCE"), ("LTIM.NS", "IT"),
    ("LTTS.NS", "IT"), ("LUPIN.NS", "PHARMA"), ("M&M.NS", "AUTO"),
    ("M&MFIN.NS", "FINANCE"), ("MANAPPURAM.NS", "FINANCE"), ("MARICO.NS", "FMCG"),
    ("MARUTI.NS", "AUTO"), ("MAXHEALTH.NS", "HEALTHCARE"), ("MCX.NS", "FINANCE"),
    ("METROPOLIS.NS", "HEALTHCARE"), ("MFSL.NS", "INSURANCE"), ("MGL.NS", "OIL & GAS"),
    ("MOTHERSON.NS", "AUTO"), ("MPHASIS.NS", "IT"), ("MRF.NS", "AUTO"),
    ("MUTHOOTFIN.NS", "FINANCE"), ("NATIONALUM.NS", "METALS"), ("NAUKRI.NS", "IT"),
    ("NAVINFLUOR.NS", "CHEMICALS"), ("NCC.NS", "INFRA"), ("NESTLEIND.NS", "FMCG"),
    ("NHPC.NS", "POWER"), ("NMDC.NS", "METALS"), ("NTPC.NS", "POWER"),
    ("OBEROIRLTY.NS", "REALTY"), ("OFSS.NS", "IT"), ("OIL.NS", "OIL & GAS"),
    ("ONGC.NS", "OIL & GAS"), ("PAGEIND.NS", "CONSUMER"), ("PAYTM.NS", "FINTECH"),
    ("PEL.NS", "FINANCE"), ("PERSISTENT.NS", "IT"), ("PETRONET.NS", "OIL & GAS"),
    ("PFC.NS", "FINANCE"), ("PIDILITIND.NS", "CHEMICALS"), ("PIIND.NS", "CHEMICALS"),
    ("PNB.NS", "BANKING"), ("POLICYBZR.NS", "FINTECH"), ("POLYCAB.NS", "CAPITAL GOODS"),
    ("POONAWALLA.NS", "FINANCE"), ("POWERGRID.NS", "POWER"), ("PRESTIGE.NS", "REALTY"),
    ("PVRINOX.NS", "MEDIA"), ("RAMCOCEM.NS", "CEMENT"), ("RBLBANK.NS", "BANKING"),
    ("RECLTD.NS", "FINANCE"), ("RELIANCE.NS", "OIL & GAS"), ("SAIL.NS", "METALS"),
    ("SBICARD.NS", "FINANCE"), ("SBILIFE.NS", "INSURANCE"), ("SBIN.NS", "BANKING"),
    ("SHREECEM.NS", "CEMENT"), ("SHRIRAMFIN.NS", "FINANCE"), ("SIEMENS.NS", "CAPITAL GOODS"),
    ("SJVN.NS", "POWER"), ("SONACOMS.NS", "AUTO"), ("SRF.NS", "CHEMICALS"),
    ("SUNPHARMA.NS", "PHARMA"), ("SUNTV.NS", "MEDIA"), ("SUPREMEIND.NS", "CAPITAL GOODS"),
    ("SYNGENE.NS", "PHARMA"), ("TATACHEM.NS", "CHEMICALS"), ("TATACOMM.NS", "TELECOM"),
    ("TATACONSUM.NS", "FMCG"), ("TATAELXSI.NS", "IT"), ("TATAMOTORS.NS", "AUTO"),
    ("TATAPOWER.NS", "POWER"), ("TATASTEEL.NS", "METALS"), ("TCS.NS", "IT"),
    ("TECHM.NS", "IT"), ("TIINDIA.NS", "AUTO"), ("TITAN.NS", "CONSUMER"),
    ("TORNTPHARM.NS", "PHARMA"), ("TRENT.NS", "RETAIL"), ("TVSMOTOR.NS", "AUTO"),
    ("UBL.NS", "FMCG"), ("ULTRACEMCO.NS", "CEMENT"), ("UNIONBANK.NS", "BANKING"),
    ("UNITDSPR.NS", "FMCG"), ("UPL.NS", "CHEMICALS"), ("VBL.NS", "FMCG"),
    ("VEDL.NS", "METALS"), ("VOLTAS.NS", "CONSUMER"), ("WIPRO.NS", "IT"),
    ("YESBANK.NS", "BANKING"), ("ZOMATO.NS", "CONSUMER TECH"), ("ZYDUSLIFE.NS", "PHARMA")
]

INSTRUMENT_MAP = {}

def load_upstox_instruments():
    global INSTRUMENT_MAP
    if INSTRUMENT_MAP:
        return
    try:
        url = "https://upstox.com"
        df_inst = pd.read_json(url, compression="gzip")
        eq_df = df_inst[df_inst["segment"] == "NSE_EQ"]
        for _, row in eq_df.iterrows():
            INSTRUMENT_MAP[row["trading_symbol"]] = row["instrument_key"]
    except Exception:
        pass

def fetch_candles_from_broker(symbol: str, config: ScanConfig):
    clean_sym = symbol.replace(".NS", "")
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")

    if config.broker_name == "UPSTOX" and config.access_token:
        load_upstox_instruments()
        inst_key = INSTRUMENT_MAP.get(clean_sym)
        if inst_key:
            try:
                encoded_key = inst_key.replace("|", "%7C")
                url = f"https://upstox.com{encoded_key}/day/{to_date}/{from_date}"
                headers = {"Accept": "application/json", "Authorization": f"Bearer {config.access_token}"}
                resp = requests.get(url, headers=headers, timeout=5).json()
                candles = resp.get("data", {}).get("candles", [])
                if candles:
                    candles.reverse()
                    df = pd.DataFrame(candles, columns=["Date", "Open", "High", "Low", "Close", "Volume", "OI"])
                    df["Date"] = pd.to_datetime(df["Date"])
                    df.set_index("Date", inplace=True)
                    return df
            except Exception:
                pass

    return yf.Ticker(symbol).history(period="3mo", interval="1d")

def find_accurate_order_blocks(df: pd.DataFrame):
    bullish_ob, bearish_ob = None, None
    vol_avg = df['Volume'].rolling(20).mean()
    current_close = float(df.iloc[-1]['Close'])

    for i in range(len(df) - 25, len(df) - 2):
        c1, c2, c3 = df.iloc[i], df.iloc[i + 1], df.iloc[i + 2]
        body_c1 = abs(c1['Close'] - c1['Open'])
        body_c2 = abs(c2['Close'] - c2['Open'])
        avg_v = vol_avg.iloc[i + 1] if not np.isnan(vol_avg.iloc[i + 1]) else c2['Volume']

        if (c1['Close'] < c1['Open'] and c2['Close'] > c2['Open'] and 
            body_c2 > body_c1 * 1.6 and c2['Volume'] > avg_v * 1.2 and c3['Low'] > c1['High']):
            if current_close > float(c1['Low']):
                bullish_ob = {"low": round(float(c1['Low']), 2), "high": round(float(c1['High']), 2)}

        if (c1['Close'] > c1['Open'] and c2['Close'] < c2['Open'] and 
            body_c2 > body_c1 * 1.6 and c2['Volume'] > avg_v * 1.2 and c3['High'] < c1['Low']):
            if current_close < float(c1['High']):
                bearish_ob = {"low": round(float(c1['Low']), 2), "high": round(float(c1['High']), 2)}

    return bullish_ob, bearish_ob

def process_single_stock(item, config: ScanConfig):
    symbol, sector = item
    try:
        df = fetch_candles_from_broker(symbol, config)
        if df is None or len(df) < 35:
            return None

        today, prev = df.iloc[-1], df.iloc[-2]
        close_p = float(today['Close'])
        if not (config.min_price <= close_p <= config.max_price):
s
