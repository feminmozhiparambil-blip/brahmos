from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import yfinance as yf

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Cfg(BaseModel):
    min_price: float = 0.0
    max_price: float = 1000000.0
    risk: float = 250.0

STOCKS = [
    ("ADANIENT.NS","INFRA"),("ADANIPORTS.NS","INFRA"),("AXISBANK.NS","BANK"),("BAJAJ-AUTO.NS","AUTO"),
    ("BAJFINANCE.NS","FIN"),("BANDHANBNK.NS","BANK"),("BANKBARODA.NS","BANK"),("BEL.NS","DEFENCE"),
    ("BHARTIARTL.NS","TELECOM"),("BHEL.NS","CAPGOODS"),("BPCL.NS","OIL"),("BSE.NS","FIN"),
    ("CANBK.NS","BANK"),("CDSL.NS","FIN"),("CIPLA.NS","PHARMA"),("COALINDIA.NS","METALS"),
    ("DLF.NS","REALTY"),("DRREDDY.NS","PHARMA"),("FEDERALBNK.NS","BANK"),("GAIL.NS","OIL"),
    ("HAL.NS","DEFENCE"),("HCLTECH.NS","IT"),("HDFCBANK.NS","BANK"),("HINDALCO.NS","METALS"),
    ("HINDCOPPER.NS","METALS"),("ICICIBANK.NS","BANK"),("IDFCFIRSTB.NS","BANK"),("IEX.NS","POWER"),
    ("INDHOTEL.NS","HOTEL"),("INDIGO.NS","AVIATION"),("INDUSINDBK.NS","BANK"),("INFY.NS","IT"),
    ("IOC.NS","OIL"),("IRCTC.NS","RAIL"),("IRFC.NS","FIN"),("ITC.NS","FMCG"),("JINDALSTEL.NS","METALS"),
    ("JIOFIN.NS","FIN"),("JSWSTEEL.NS","METALS"),("KOTAKBANK.NS","BANK"),("LT.NS","INFRA"),
    ("LUPIN.NS","PHARMA"),("M&M.NS","AUTO"),("MARUTI.NS","AUTO"),("MCX.NS","FIN"),("NMDC.NS","METALS"),
    ("NTPC.NS","POWER"),("ONGC.NS","OIL"),("PFC.NS","FIN"),("PNB.NS","BANK"),("POWERGRID.NS","POWER"),
    ("RECLTD.NS","FIN"),("RELIANCE.NS","OIL"),("SAIL.NS","METALS"),("SBIN.NS","BANK"),
    ("SUNPHARMA.NS","PHARMA"),("TATAMOTORS.NS","AUTO"),("TATAPOWER.NS","POWER"),("TATASTEEL.NS","METALS"),
    ("TCS.NS","IT"),("TECHM.NS","IT"),("TITAN.NS","CONSUMER"),("TRENT.NS","RETAIL"),("VEDL.NS","METALS"),
    ("WIPRO.NS","IT"),("ZOMATO.NS","TECH")
]

def scan_one(item, c: Cfg):
    sym, sec = item
    try:
        df = yf.Ticker(sym).history(period="2mo", interval="1d")
        if df is None or len(df) < 25: return None
        td, pr = df.iloc[-1], df.iloc[-2]
        cp = float(td['Close'])
        chg = round(((cp - float(pr['Close'])) / float(pr['Close'])) * 100, 2)
        tp = (df['High'] + df['Low'] + df['Close']) / 3.0
        vwap = round(float(((tp * df['Volume']).rolling(20).sum() / df['Volume'].rolling(20).sum()).iloc[-1]), 2)
        ema = float(df['Close'].ewm(span=20).mean().iloc[-1])
        vrat = round(float(td['Volume']) / float(df['Volume'].rolling(20).mean().iloc[-1]), 2)
        bull_ob, bear_ob = None, None
        for i in range(len(df)-15, len(df)-2):
            c1, c2, c3 = df.iloc[i], df.iloc[i+1], df.iloc[i+2]
            if c1['Close'] < c1['Open'] and c2['Close'] > c2['Open'] and c3['Low'] > c1['High']:
                bull_ob = {"low": round(float(c1['Low']), 2), "high": round(float(c1['High']), 2)}
            if c1['Close'] > c1['Open'] and c2['Close'] < c2['Open'] and c3['High'] < c1['Low']:
                bear_ob = {"low": round(float(c1['Low']), 2), "high": round(float(c1['High']), 2)}
        bs = (30 if cp > vwap else 0) + (30 if cp > ema else 0) + (20 if chg > 0.5 else 0) + (20 if vrat > 1.2 else 0)
        brs = (30 if cp < vwap else 0) + (30 if cp < ema else 0) + (20 if chg < -0.5 else 0) + (20 if vrat > 1.2 else 0)
        if bs >= brs:
            tr, sc = "BULLISH", bs
            sl = bull_ob['low'] if bull_ob else round(cp * 0.988, 2)
            tgt = round(cp + max(cp - sl, 1.0) * 2, 2)
        else:
            tr, sc = "BEARISH", brs
            sl = bear_ob['high'] if bear_ob else round(cp * 1.012, 2)
            tgt = round(cp - max(sl - cp, 1.0) * 2, 2)
        cndl = [{"time": i.strftime("%Y-%m-%d"), "open": round(float(r['Open']),2), "high": round(float(r['High']),2), "low": round(float(r['Low']),2), "close": round(float(r['Close']),2)} for i, r in df.tail(25).iterrows()]
        vw_l = [{"time": i.strftime("%Y-%m-%d"), "value": round(float(v),2)} for i, v in ((tp*df['Volume']).rolling(20).sum()/df['Volume'].rolling(20).sum()).tail(25).items() if not np.isnan(v)]
        return {"symbol": sym.replace(".NS",""), "sector": sec, "close": round(cp,2), "change_pct": chg, "trend": tr, "score": sc, "vol": vrat, "vwap": vwap, "bull_ob": bull_ob, "bear_ob": bear_ob, "sl": sl, "target": tgt, "candles": cndl, "vwap_line": vw_l}
    except Exception:
        return None

@app.post("/api/scan")
def api_scan(c: Cfg):
    with ThreadPoolExecutor(max_workers=15) as ex:
        res = [r for r in ex.map(lambda x: scan_one(x, c), STOCKS) if r]
    b = sorted([s for s in res if s["trend"]=="BULLISH"], key=lambda x: x["score"], reverse=True)
    r = sorted([s for s in res if s["trend"]=="BEARISH"], key=lambda x: x["score"], reverse=True)
    return {"total": len(res), "b_cnt": len(b), "r_cnt": len(r), "t3b": b[:3], "t3r": r[:3], "stocks": sorted(res, key=lambda x: x["score"], reverse=True)}

HTML_UI = """<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BRAHMOS F&O</title><script src="https://unpkg.com"></script><style>
*{box-sizing:border-box;margin:0;padding:0;font-family:sans-serif}body{background:#f1f5f9;color:#1e293b;font-size:13px}
header{background:#fff;border-bottom:1px solid #cbd5e1;padding:10px 18px;display:flex;justify-content:space-between;align-items:center;position:sticky;top:0;z-index:20}
.brand{background:#0f172a;color:#34d399;font-weight:900;padding:6px 12px;border-radius:8px}.btn{background:#059669;color:#fff;border:none;padding:7px 14px;border-radius:8px;font-weight:700;cursor:pointer}
.wrap{max-width:1400px;margin:12px auto;padding:0 12px}.g2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px;margin-bottom:12px}
.box{background:#fff;border-radius:12px;padding:12px;border:1px solid #e2e8f0}.g3{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px}
.split{display:grid;grid-template-columns:1fr 1.2fr;gap:12px}@media(max-width:900px){.split{grid-template-columns:1fr}}
.card{border-radius:12px;padding:12px;cursor:pointer;display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.b{background:linear-gradient(135deg,#f0fdf4,#dcfce7);border:1.5px solid #4ade80}.r{background:linear-gradient(135deg,#fef2f2,#fee2e2);border:1.5px solid #f87171}
.lvl{padding:2px 6px;border-radius:4px;font-size:10px;font-weight:800;margin-bottom:3px;min-width:80px;display:flex;justify-content:space-between}
.modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,0.75);z-index:50;align-items:center;justify-content:center;padding:12px}.modal.open{display:flex}
</style></head><body>
<header><div style="display:flex;gap:10px;align-items:center"><span class="brand">🚀 BRAHMOS</span><input id="q" onkeyup="draw()" placeholder="Search F&O..." style="padding:6px 10px;border:1px solid #cbd5e1;border-radius:8px"></div><div style="display:flex;gap:10px;align-items:center"><label style="font-size:11px;font-weight:700"><input type="checkbox" id="ar" onchange="tog()"> Auto 60s</label><button onclick="scan()" id="sb" class="btn">↻ Scan Live</button></div></header>
<div class="wrap"><div class="g2"><div class="box" style="border-color:#86efac"><b style="color:#047857">▲ TOP 3 BULLISH (VWAP + OB)</b><div id="t3b" class="g3">Click Scan</div></div><div class="box" style="border-color:#fca5a5"><b style="color:#be123c">▼ TOP 3 BEARISH (VWAP + OB)</b><div id="t3r" class="g3">Click Scan</div></div></div>
<div class="box" style="margin-bottom:12px;display:flex;gap:8px"><button onclick="sf('ALL')" class="btn" style="background:#4f46e5">All <span id="ca">0</span></button><button onclick="sf('BULLISH')" class="btn" style="background:#dcfce7;color:#047857">Bullish <span id="cb">0</span></button><button onclick="sf('BEARISH')" class="btn" style="background:#fee2e2;color:#be123c">Bearish <span id="cr">0</span></button></div>
<div class="split"><div class="box"><b>F&O HEATMAP & FLOW</b><div id="tiles" style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px"></div></div><div id="cards"></div></div></div>
<div id="cm" class="modal"><div class="box" style="max-width:850px;width:100%"><div style="display:flex;justify-content:space-between;margin-bottom:8px"><b id="mt">Chart</b><button onclick="document.getElementById('cm').classList.remove('open')" style="padding:4px 10px">✕</button></div><div id="cbx" style="height:380px"></div></div></div>
<script>
let data=[],flt='ALL',tm=null;function tog(){if(document.getElementById('ar').checked){scan();tm=setInterval(scan,60000)}else clearInterval(tm)}function sf(t){flt=t;draw()}
async function scan(){const b=document.getElementById('sb');b.innerText='Scanning...';const r=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();data=d.stocks;document.getElementById('ca').innerText=d.total;document.getElementById('cb').innerText=d.b_cnt;document.getElementById('cr').innerText=d.r_cnt;r3('t3b',d.t3b,1);r3('t3r',d.t3r,0);draw();b.innerText='↻ Scan Live'}
function r3(id,l,b){document.getElementById(id).innerHTML=l.map((s,i)=>`<div onclick='oc(${JSON.stringify(s)})' class="card ${b?'b':'r'}" style="display:block;padding:8px;margin:0"><b>#${i+1} ${s.symbol}</b><div style="color:${b?'#047857':'#be123c'};font-weight:800">₹${s.close} (${s.change_pct}%)</div><div style="font-size:10px">Tgt:${s.target} SL:${s.sl}</div></div>`).join('')}
function draw(){const q=document.getElementById('q').value.toUpperCase();const f=data.filter(s=>(flt=='ALL'||s.trend==flt)&&s.symbol.includes(q));document.getElementById('tiles').innerHTML=f.slice(0,24).map(s=><div onclick='oc(${JSON.stringify(s)})' class="card ${s.trend=='BULLISH'?'b':'r'}" style="display:block;padding:8px;margin:0"><b>${s.symbol}</b><div>${s.change_pct}%</div><small>VWAP ₹${s.vwap}</small></div>).join('');document.getElementById('cards').innerHTML=f.map(s=>{const b=s.trend=='BULLISH';const ob=b?(s.bull_ob?s.bull_ob.low+'-'+s.bull_ob.high:s.sl):(s.bear_ob?s.bear_ob.low+'-'+s.bear_ob.high:s.sl);return<div onclick='oc(${JSON.stringify(s)})' class="card ${b?'b':'r'}"><div><b>${s.symbol}</b> <small>${s.sector}</small><div style="font-size:15px;font-weight:900;color:${b?'#047857':'#be123c'}">₹${s.close} (${s.change_pct}%)</div><small>Vol: ${s.vol}x • OB: ₹${ob}</small></div><div style="background:#fff;padding:6px;border-radius:8px"><div class="lvl" style="background:#fff1f2;color:#be123c"><span>TGT</span><span>₹${s.target}</span></div><div class="lvl" style="background:#eff6ff;color:#1d4ed8"><span>VWAP</span><span>₹${s.vwap}</span></div><div class="lvl" style="background:#ecfdf5;color:#047857;margin:0"><span>SL</span><span>₹${s.sl}</span></div></div></div>}).join('')}
function oc(s){document.getElementById('cm').classList.add('open');document.getElementById('mt').innerText=${s.symbol} (₹${s.close}) - VWAP & Order Block;const box=document.getElementById('cbx');box.innerHTML='';const c=LightweightCharts.createChart(box,{width:box.clientWidth,height:380});const cs=c.addCandlestickSeries({upColor:'#10b981',downColor:'#ef4444'});cs.setData(s.candles);const vs=c.addLineSeries({color:'#2563eb',lineWidth:2});vs.setData(s.vwap_line);if(s.bull_ob)cs.createPriceLine({price:s.bull_ob.low,color:'#059669',lineWidth:2,title:'BULL OB'});if(s.bear_ob)cs.createPriceLine({price:s.bear_ob.high,color:'#e11d48',lineWidth:2,title:'BEAR OB'});c.timeScale().fitContent()}
"""
@app.get("/", response_class=HTMLResponse)
def home():
return HTML_UI
