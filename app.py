from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import yfinance as yf
import requests

app = FastAPI(title="BRAHMOS F&O Screener")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ScanConfig(BaseModel):
    broker_name: str = "FALLBACK"
    api_key: str = ""
    access_token: str = ""
    min_price: float = 0.0
    max_price: float = 1000000.0
    risk_per_trade: float = 250.0

ALL_FNO_STOCKS = [
    ("ADANIENT.NS", "INFRA"), ("ADANIPORTS.NS", "INFRA"), ("ASHOKLEY.NS", "AUTO"),
    ("ASIANPAINT.NS", "CONSUMER"), ("AUBANK.NS", "BANKING"), ("AUROPHARMA.NS", "PHARMA"),
    ("AXISBANK.NS", "BANKING"), ("BAJAJ-AUTO.NS", "AUTO"), ("BAJFINANCE.NS", "FINANCE"),
    ("BANDHANBNK.NS", "BANKING"), ("BANKBARODA.NS", "BANKING"), ("BEL.NS", "DEFENCE"),
    ("BHARTIARTL.NS", "TELECOM"), ("BHEL.NS", "CAP GOODS"), ("BIOCON.NS", "PHARMA"),
    ("BPCL.NS", "OIL & GAS"), ("BSE.NS", "FINANCE"), ("CANBK.NS", "BANKING"),
    ("CDSL.NS", "FINANCE"), ("CHOLAFIN.NS", "FINANCE"), ("CIPLA.NS", "PHARMA"),
    ("COALINDIA.NS", "METALS"), ("COFORGE.NS", "IT"), ("DABUR.NS", "FMCG"),
    ("DLF.NS", "REALTY"), ("DRREDDY.NS", "PHARMA"), ("EICHERMOT.NS", "AUTO"),
    ("EXIDEIND.NS", "AUTO"), ("FEDERALBNK.NS", "BANKING"), ("GAIL.NS", "OIL & GAS"),
    ("GODREJPROP.NS", "REALTY"), ("GRASIM.NS", "CEMENT"), ("HAL.NS", "DEFENCE"),
    ("HAVELLS.NS", "CONSUMER"), ("HCLTECH.NS", "IT"), ("HDFCBANK.NS", "BANKING"),
    ("HEROMOTOCO.NS", "AUTO"), ("HINDALCO.NS", "METALS"), ("HINDCOPPER.NS", "METALS"),
    ("HINDPETRO.NS", "OIL & GAS"), ("HINDUNILVR.NS", "FMCG"), ("ICICIBANK.NS", "BANKING"),
    ("IDFCFIRSTB.NS", "BANKING"), ("IEX.NS", "POWER"), ("INDHOTEL.NS", "HOTEL"),
    ("INDIGO.NS", "AVIATION"), ("INDUSINDBK.NS", "BANKING"), ("INDUSTOWER.NS", "TELECOM"),
    ("INFY.NS", "IT"), ("IOC.NS", "OIL & GAS"), ("IRCTC.NS", "RAILWAYS"),
    ("IRFC.NS", "FINANCE"), ("ITC.NS", "FMCG"), ("JINDALSTEL.NS", "METALS"),
    ("JIOFIN.NS", "FINANCE"), ("JSWSTEEL.NS", "METALS"), ("KOTAKBANK.NS", "BANKING"),
    ("LAURUSLABS.NS", "PHARMA"), ("LICHSGFIN.NS", "FINANCE"), ("LT.NS", "INFRA"),
    ("LUPIN.NS", "PHARMA"), ("M&M.NS", "AUTO"), ("MANAPPURAM.NS", "FINANCE"),
    ("MARUTI.NS", "AUTO"), ("MCX.NS", "FINANCE"), ("MOTHERSON.NS", "AUTO"),
    ("NATIONALUM.NS", "METALS"), ("NMDC.NS", "METALS"), ("NTPC.NS", "POWER"),
    ("ONGC.NS", "OIL & GAS"), ("PFC.NS", "FINANCE"), ("PNB.NS", "BANKING"),
    ("POLYCAB.NS", "CAP GOODS"), ("POWERGRID.NS", "POWER"), ("RBLBANK.NS", "BANKING"),
    ("RECLTD.NS", "FINANCE"), ("RELIANCE.NS", "OIL & GAS"), ("SAIL.NS", "METALS"),
    ("SBIN.NS", "BANKING"), ("SHRIRAMFIN.NS", "FINANCE"), ("SUNPHARMA.NS", "PHARMA"),
    ("TATAMOTORS.NS", "AUTO"), ("TATAPOWER.NS", "POWER"), ("TATASTEEL.NS", "METALS"),
    ("TCS.NS", "IT"), ("TECHM.NS", "IT"), ("TITAN.NS", "CONSUMER"),
    ("TRENT.NS", "RETAIL"), ("TVSMOTOR.NS", "AUTO"), ("ULTRACEMCO.NS", "CEMENT"),
    ("VEDL.NS", "METALS"), ("VOLTAS.NS", "CONSUMER"), ("WIPRO.NS", "IT"),
    ("ZOMATO.NS", "TECH"), ("ZYDUSLIFE.NS", "PHARMA")
]

def find_ob(df):
    bull_ob, bear_ob = None, None
    vol_avg = df['Volume'].rolling(20).mean()
    curr_close = float(df.iloc[-1]['Close'])
    for i in range(len(df) - 20, len(df) - 2):
        c1, c2, c3 = df.iloc[i], df.iloc[i + 1], df.iloc[i + 2]
        b1, b2 = abs(c1['Close'] - c1['Open']), abs(c2['Close'] - c2['Open'])
        av = vol_avg.iloc[i + 1] if not np.isnan(vol_avg.iloc[i + 1]) else c2['Volume']
        if c1['Close'] < c1['Open'] and c2['Close'] > c2['Open'] and b2 > b1 * 1.5 and c2['Volume'] > av * 1.2 and c3['Low'] > c1['High']:
            if curr_close > float(c1['Low']):
                bull_ob = {"low": round(float(c1['Low']), 2), "high": round(float(c1['High']), 2)}
        if c1['Close'] > c1['Open'] and c2['Close'] < c2['Open'] and b2 > b1 * 1.5 and c2['Volume'] > av * 1.2 and c3['High'] < c1['Low']:
            if curr_close < float(c1['High']):
                bear_ob = {"low": round(float(c1['Low']), 2), "high": round(float(c1['High']), 2)}
    return bull_ob, bear_ob

def scan_one(item, cfg: ScanConfig):
    sym, sec = item
    try:
        df = yf.Ticker(sym).history(period="3mo", interval="1d")
        if df is None or len(df) < 30: return None
        td, pr = df.iloc[-1], df.iloc[-2]
        cp = float(td['Close'])
        if not (cfg.min_price <= cp <= cfg.max_price): return None
        chg = round(((cp - float(pr['Close'])) / float(pr['Close'])) * 100, 2)
        tp = (df['High'] + df['Low'] + df['Close']) / 3.0
        df['VWAP'] = (tp * df['Volume']).rolling(20).sum() / df['Volume'].rolling(20).sum()
        vwap = round(float(df['VWAP'].iloc[-1]), 2)
        ema20 = float(df['Close'].ewm(span=20).mean().iloc[-1])
        vsma = float(df['Volume'].rolling(20).mean().iloc[-1])
        vrat = round(float(td['Volume']) / vsma, 2) if vsma > 0 else 1.0
        bull_ob, bear_ob = find_ob(df)
        bs, brs = 0, 0
        if cp > float(td['Open']) and chg > 0.5: bs += 25
        if cp > vwap: bs += 30
        if cp > ema20: bs += 25
        if vrat >= 1.3: bs += 20
        if cp < float(td['Open']) and chg < -0.5: brs += 25
        if cp < vwap: brs += 30
        if cp < ema20: brs += 25
        if vrat >= 1.3: brs += 20
        if bs >= brs:
            trend, score = "BULLISH", bs
            sl = bull_ob['low'] if bull_ob else round(cp * 0.988, 2)
            tgt = round(cp + max(cp - sl, 1.0) * 2, 2)
        else:
            trend, score = "BEARISH", brs
            sl = bear_ob['high'] if bear_ob else round(cp * 1.012, 2)
            tgt = round(cp - max(sl - cp, 1.0) * 2, 2)
        qty = max(1, int(cfg.risk_per_trade // max(abs(cp - sl), 1.0)))
        candles = [{"time": i.strftime("%Y-%m-%d"), "open": round(float(r['Open']), 2), "high": round(float(r['High']), 2), "low": round(float(r['Low']), 2), "close": round(float(r['Close']), 2)} for i, r in df.tail(30).iterrows()]
        vwap_l = [{"time": i.strftime("%Y-%m-%d"), "value": round(float(r['VWAP']), 2)} for i, r in df.tail(30).iterrows() if not np.isnan(r['VWAP'])]
        return {"symbol": sym.replace(".NS", ""), "sector": sec, "close": round(cp, 2), "change_pct": chg, "trend": trend, "score": score, "vol_ratio": vrat, "vwap": vwap, "bull_ob": bull_ob, "bear_ob": bear_ob, "sl": sl, "target": tgt, "qty": qty, "candles": candles, "vwap_line": vwap_l}
    except Exception:
        return None

@app.post("/api/scan")
def api_scan(cfg: ScanConfig):
    with ThreadPoolExecutor(max_workers=15) as ex:
        res = [r for r in ex.map(lambda x: scan_one(x, cfg), ALL_FNO_STOCKS) if r]
    bulls = sorted([s for s in res if s["trend"] == "BULLISH"], key=lambda x: x["score"], reverse=True)
    bears = sorted([s for s in res if s["trend"] == "BEARISH"], key=lambda x: x["score"], reverse=True)
    return {"total": len(res), "bullish_count": len(bulls), "bearish_count": len(bears), "top3_bullish": bulls[:3], "top3_bearish": bears[:3], "stocks": sorted(res, key=lambda x: x["score"], reverse=True)}

HTML_UI = """<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BRAHMOS F&O Screener</title><script src="https://tailwindcss.com"></script><script src="https://unpkg.com"></script><style>body{background:#f4f6f9;font-family:sans-serif}.bull{background:#f0fdf4;border:1.5px solid #4ade80}.bear{background:#fef2f2;border:1.5px solid #f87171}</style></head><body class="text-slate-800">
<header class="bg-white border-b px-4 py-2.5 flex flex-wrap justify-between items-center sticky top-0 z-20 shadow-sm"><div class="flex items-center gap-3"><span class="bg-slate-900 text-emerald-400 font-black px-3 py-1 rounded-lg text-sm">🚀 BRAHMOS</span><input id="q" onkeyup="draw()" placeholder="Search F&O..." class="bg-slate-100 rounded px-3 py-1 text-xs border"></div><div class="flex items-center gap-2"><label class="text-xs font-bold bg-emerald-50 text-emerald-800 px-2.5 py-1 rounded-full border border-emerald-200 cursor-pointer"><input type="checkbox" id="ar" onchange="togAR()"> Auto-Refresh</label><button onclick="scan()" id="sb" class="bg-emerald-600 text-white px-3.5 py-1 rounded-lg text-xs font-bold">↻ Scan Live</button></div></header>
<main class="max-w-7xl mx-auto p-3 space-y-3"><div class="grid md:grid-cols-2 gap-3"><div class="bg-white p-3 rounded-xl border border-emerald-200"><div class="text-xs font-black text-emerald-700 mb-2">▲ TOP 3 CONFIRMED BULLISH</div><div id="t3b" class="grid grid-cols-3 gap-2 text-xs text-slate-400">Click Scan Live</div></div><div class="bg-white p-3 rounded-xl border border-rose-200"><div class="text-xs font-black text-rose-700 mb-2">▼ TOP 3 CONFIRMED BEARISH</div><div id="t3r" class="grid grid-cols-3 gap-2 text-xs text-slate-400">Click Scan Live</div></div></div>
<div class="bg-white p-2.5 rounded-xl border flex justify-between items-center text-xs"><div class="flex gap-1.5"><button onclick="sf('ALL')" class="bg-indigo-600 text-white px-3 py-1 rounded-full font-bold">All <span id="ca">0</span></button><button onclick="sf('BULLISH')" class="text-emerald-700 px-3 py-1 font-bold">Bullish <span id="cb">0</span></button><button onclick="sf('BEARISH')" class="text-rose-700 px-3 py-1 font-bold">Bearish <span id="cr">0</span></button></div><span class="text-slate-400">Click any card for VWAP + Order Block Chart</span></div>
<div id="cards" class="grid md:grid-cols-2 lg:grid-cols-3 gap-3"></div></main>
<div id="cm" class="hidden fixed inset-0 bg-black/60 z-50 flex items-center justify-center p-4"><div class="bg-white rounded-2xl max-w-3xl w-full p-4"><div class="flex justify-between items-center pb-2 mb-2 border-b"><h3 id="mt" class="font-black">Chart</h3><button onclick="document.getElementById('cm').classList.add('hidden')" class="bg-slate-200 px-2.5 py-1 rounded text-xs font-bold">✕ Close</button></div><div id="cbx" class="w-full h-96"></div></div></div>
<script>let data=[],flt='ALL',tm=null;function togAR(){if(document.getElementById('ar').checked){scan();tm=setInterval(scan,60000)}else clearInterval(tm)}function sf(t){flt=t;draw()}
async function scan(){const b=document.getElementById('sb');b.innerText='Scanning...';b.disabled=true;try{const r=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();data=d.stocks;document.getElementById('ca').innerText=d.total;document.getElementById('cb').innerText=d.bullish_count;document.getElementById('cr').innerText=d.bearish_count;r3('t3b',d.top3_bullish,1);r3('t3r',d.top3_bearish,0);draw()}catch(e){alert('Error')}b.innerText='↻ Scan Live';b.disabled=false}
function r3(id,l,b){document.getElementById(id).innerHTML=l.map((s,i)=>`<div onclick='oc(${JSON.stringify(s)})' class="cursor-pointer p-2 rounded-lg ${b?'bull':'bear'}"><div class="font-black text-slate-900">#${i+1} ${s.symbol}</div><div class="font-bold ${b?'text-emerald-700':'text-rose-700'}">₹${s.close} (${s.change_pct}%)</div><div class="text-[10px] mt-1">Tgt: ₹${s.target} | SL: ₹${s.sl}</div></div>`).join('')}
function draw(){const q=document.getElementById('q').value.toUpperCase();const f=data.filter(s=>(flt=='ALL'||s.trend==flt)&&s.symbol.includes(q));document.getElementById('cards').innerHTML=f.map(s=>{const b=s.trend=='BULLISH';return`<div onclick='oc(${JSON.stringify(s)})' class="cursor-pointer p-3 rounded-xl shadow-sm ${b?'bull':'bear'}"><div class="flex justify-between font-black text-sm"><span>${s.symbol} <span class="text-[10px] text-slate-500">${s.sector}</span></span><span class="${b?'text-emerald-700':'text-rose-700'}">${s.change_pct}%</span></div><div class="text-xs mt-1">Close: <b>₹${s.close}</b> • VWAP: <b class="text-blue-700">₹${s.vwap}</b> • Vol: <b>${s.vol_ratio}x</b></div><div class="flex justify-between text-[11px] mt-2 pt-1.5 border-t border-black/10 font-bold"><span>OB: ₹${b?(s.bull_ob?s.bull_ob.low+'-'+s.bull_ob.high:s.sl):(s.bear_ob?s.bear_ob.low+'-'+s.bear_ob.high:s.sl)}</span><span>Tgt: ₹${s.target} | SL: ₹${s.sl}</span></div></div>`}).join('')}
function oc(s){document.getElementById('cm').classList.remove('hidden');document.getElementById('mt').innerText=`${s.symbol} (₹${s.close}) - VWAP & Order Block`;const box=document.getElementById('cbx');box.innerHTML='';const c=LightweightCharts.createChart(box,{width:box.clientWidth,height:380});const cs=c.addCandlestickSeries({upColor:'#10b981',downColor:'#ef4444'});cs.setData(s.candles);const vs=c.addLineSeries({color:'#2563eb',lineWidth:2});vs.setData(s.vwap_line);if(s.bull_ob){cs.createPriceLine({price:s.bull_ob.low,color:'#059669',lineWidth:2,title:'BULL OB'})}if(s.bear_ob){cs.createPriceLine({price:s.bear_ob.high,color:'#e11d48',lineWidth:2,title:'BEAR OB'})}c.timeScale().fitContent()}</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_UI
