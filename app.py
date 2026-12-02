from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import yfinance as yf

app = FastAPI(title="BRAHMOS F&O Screener")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ScanConfig(BaseModel):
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

HTML_UI = """<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BRAHMOS | Institutional F&O Flow</title><script src="https://unpkg.com"></script><style>
*{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI',system-ui,sans-serif}body{background:#f1f5f9;color:#1e293b;font-size:13px}
header{background:#fff;border-bottom:1px solid #cbd5e1;padding:10px 20px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;position:sticky;top:0;z-index:30}
.brand{background:#0f172a;color:#34d399;font-weight:900;padding:6px 14px;border-radius:8px;font-size:15px}
.search-box{background:#f8fafc;border:1px solid #cbd5e1;padding:6px 12px;border-radius:8px;font-size:12px;width:200px}
.btn-scan{background:#059669;color:#fff;border:none;padding:7px 16px;border-radius:8px;font-weight:700;font-size:12px;cursor:pointer}
.ar-pill{background:#ecfdf5;color:#065f46;border:1px solid #a7f3d0;padding:5px 12px;border-radius:20px;font-size:11px;font-weight:700;cursor:pointer}
.container{max-width:1440px;margin:14px auto;padding:0 14px}.top3-wrap{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;margin-bottom:14px}
.panel{background:#fff;border-radius:12px;padding:12px;border:1px solid #e2e8f0}.t3-cards{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px}
HTML_UI = """<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BRAHMOS | Institutional F&O Flow</title><script src="https://unpkg.com"></script><style>
*{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI',system-ui,sans-serif}body{background:#f1f5f9;color:#1e293b;font-size:13px}
header{background:#fff;border-bottom:1px solid #cbd5e1;padding:10px 20px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;position:sticky;top:0;z-index:30}
.brand{background:#0f172a;color:#34d399;font-weight:900;padding:6px 14px;border-radius:8px;font-size:15px}
.search-box{background:#f8fafc;border:1px solid #cbd5e1;padding:6px 12px;border-radius:8px;font-size:12px;width:200px}
.btn-scan{background:#059669;color:#fff;border:none;padding:7px 16px;border-radius:8px;font-weight:700;font-size:12px;cursor:pointer}
.ar-pill{background:#ecfdf5;color:#065f46;border:1px solid #a7f3d0;padding:5px 12px;border-radius:20px;font-size:11px;font-weight:700;cursor:pointer}
.container{max-width:1440px;margin:14px auto;padding:0 14px}.top3-wrap{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px;margin-bottom:14px}
.panel{background:#fff;border-radius:12px;padding:12px;border:1px solid #e2e8f0}.t3-cards{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px}
.filter-bar{background:#fff;padding:8px 14px;border-radius:12px;border:1px solid #e2e8f0;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;margin-bottom:14px;gap:10px}
.tab{border:none;padding:5px 14px;border-radius:20px;font-weight:700;font-size:12px;cursor:pointer;background:#f1f5f9;color:#475569}.tab.active{background:#4f46e5;color:#fff}
.split-grid{display:grid;grid-template-columns:1fr 1.15fr;gap:14px}@media(max-width:1024px){.split-grid{grid-template-columns:1fr}}
.left-split{display:grid;grid-template-columns:0.8fr 1.2fr;gap:10px}.breadth-box{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:8px;display:flex;justify-content:space-around;text-align:center;margin-bottom:10px}
.sec-row{display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #f1f5f9;font-size:11px;font-weight:700}
.tiles-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;max-height:640px;overflow-y:auto}.tile{background:#fff;border-radius:8px;padding:8px;cursor:pointer;border:1.5px solid #e2e8f0}
.tile.b{border-color:#86efac}.tile.r{border-color:#fca5a5}.cards-col{display:flex;flex-direction:column;gap:10px;max-height:690px;overflow-y:auto}
.s-card{border-radius:12px;padding:12px;cursor:pointer;display:flex;justify-content:space-between;align-items:center;gap:12px}
.s-card.b{background:linear-gradient(135deg,#f0fdf4,#dcfce7);border:1.5px solid #4ade80}.s-card.r{background:linear-gradient(135deg,#fef2f2,#fee2e2);border:1.5px solid #f87171}
.badge{width:28px;height:28px;border-radius:6px;color:#fff;font-weight:900;font-size:11px;display:flex;align-items:center;justify-content:center}
.score-ring{width:28px;height:28px;border-radius:50%;background:#fff;font-weight:900;font-size:11px;display:flex;align-items:center;justify-content:center}
.chart-box{background:rgba(255,255,255,0.92);padding:8px;border-radius:8px;display:flex;align-items:center;gap:10px;border:1px solid #fff}
.lvl{padding:3px 6px;border-radius:4px;font-size:10px;font-weight:800;display:flex;justify-content:space-between;min-width:85px;margin-bottom:3px}
.lvl-t{background:#fff1f2;color:#be123c;border:1px solid #fecdd3}.lvl-v{background:#eff6ff;color:#1d4ed8;border:1px solid #bfdbfe}.lvl-s{background:#ecfdf5;color:#047857;border:1px solid #a7f3d0;margin-bottom:0}
.modal{display:none;position:fixed;inset:0;background:rgba(15,23,42,0.75);z-index:50;align-items:center;justify-content:center;padding:16px}.modal.open{display:flex}.modal-body{background:#fff;border-radius:16px;max-width:880px;width:100%;padding:18px}
</style></head><body>
<header><div style="display:flex;align-items:center;gap:12px"><span class="brand">🚀 BRAHMOS</span><input id="q" onkeyup="draw()" placeholder="Search F&O..." class="search-box"></div><div style="display:flex;align-items:center;gap:10px"><label class="ar-pill"><input type="checkbox" id="ar" onchange="togAR()"> Auto-Refresh (60s)</label><button onclick="scan()" id="sb" class="btn-scan">↻ Scan Live</button></div></header>
<div class="container">
<div class="top3-wrap">
<div class="panel" style="border-color:#86efac"><div style="font-weight:900;color:#047857;font-size:12px">▲ TOP 3 CONFIRMED BULLISH (ABOVE VWAP + OB)</div><div id="t3b" class="t3-cards"><div style="color:#94a3b8;font-size:11px">Click "Scan Live"</div></div></div>
<div class="panel" style="border-color:#fca5a5"><div style="font-weight:900;color:#be123c;font-size:12px">▼ TOP 3 CONFIRMED BEARISH (BELOW VWAP + OB)</div><div id="t3r" class="t3-cards"><div style="color:#94a3b8;font-size:11px">Click "Scan Live"</div></div></div>
</div>
<div class="filter-bar"><div style="display:flex;gap:6px"><button id="bALL" onclick="sf('ALL')" class="tab active">All <span id="ca">0</span></button><button id="bBULLISH" onclick="sf('BULLISH')" class="tab" style="color:#047857">Bullish <span id="cb">0</span></button><button id="bBEARISH" onclick="sf('BEARISH')" class="tab" style="color:#be123c">Bearish <span id="cr">0</span></button></div><div><span style="color:#64748b;font-weight:700;font-size:11px">SECTOR: </span><select id="secSel" onchange="draw()" style="padding:4px 8px;border-radius:6px;border:1px solid #cbd5e1;font-size:12px"><option value="ALL">All sectors</option></select></div></div>
<div class="split-grid">
<div class="panel left-split">
<div style="border-right:1px solid #f1f5f9;padding-right:8px;display:flex;flex-direction:column;justify-content:space-between">
<div><div style="font-size:10px;font-weight:800;color:#64748b;margin-bottom:6px">F&O BREADTH & FLOW</div>
<div class="breadth-box"><div><div style="font-size:9px;font-weight:800;color:#059669">▲ BULLISH</div><div id="bigB" style="font-size:20px;font-weight:900;color:#059669">0</div></div><div style="width:1px;background:#e2e8f0"></div><div><div style="font-size:9px;font-weight:800;color:#e11d48">▼ BEARISH</div><div id="bigR" style="font-size:20px;font-weight:900;color:#e11d48">0</div></div></div>
<div id="secList"></div></div>
<svg viewBox="0 0 200 100" style="width:100%;height:80px;margin-top:10px"><path d="M 5 50 Q 80 10, 195 15" fill="none" stroke="#10b981" stroke-width="2"/><line x1="5" y1="50" x2="195" y2="50" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="3,3"/><path d="M 5 50 Q 80 90, 195 85" fill="none" stroke="#ef4444" stroke-width="2"/><circle cx="5" cy="50" r="3.5" fill="#0f172a"/></svg>
</div>
<div><div style="font-size:10px;font-weight:800;color:#64748b;margin-bottom:6px">F&O HEATMAP TILES</div><div id="tiles" class="tiles-grid"></div></div>
</div>
<div id="cards" class="cards-col"><div class="panel" style="text-align:center;padding:40px;color:#64748b">മുകളിലെ <b>↻ Scan Live</b> ബട്ടൺ അമർത്തുക.</div></div>
</div></div>
<div id="cm" class="modal"><div class="modal-body"><div style="display:flex;justify-content:space-between;align-items:center;padding-bottom:8px;margin-bottom:8px;border-bottom:1px solid #e2e8f0"><h3 id="mt" style="font-size:16px;font-weight:900">Chart</h3><button onclick="document.getElementById('cm').classList.remove('open')" style="background:#e2e8f0;border:none;padding:5px 12px;border-radius:6px;font-weight:700;cursor:pointer">✕ Close</button></div><div id="cbx" style="width:100%;height:400px"></div><div style="margin-top:8px;font-size:12px;font-weight:700;display:flex;gap:16px"><span style="color:#2563eb">━ Institutional VWAP</span><span style="color:#059669">━ Bullish Order Block</span><span style="color:#e11d48">━ Bearish Order Block</span></div></div></div>
<script>
let data=[],flt='ALL',tm=null;
function togAR(){if(document.getElementById('ar').checked){scan();tm=setInterval(scan,60000)}else clearInterval(tm)}
function sf(t){flt=t;['ALL','BULLISH','BEARISH'].forEach(x=>document.getElementById('b'+x).classList.toggle('active',x===t));draw()}
async function scan(){const b=document.getElementById('sb');b.innerText='Scanning...';b.disabled=true;try{const r=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();data=d.stocks;document.getElementById('ca').innerText=d.total;document.getElementById('cb').innerText=d.bullish_count;document.getElementById('cr').innerText=d.bearish_count;document.getElementById('bigB').innerText=d.bullish_count;document.getElementById('bigR').innerText=d.bearish_count;buildSectors();r3('t3b',d.top3_bullish,1);r3('t3r',d.top3_bearish,0);draw()}catch(e){alert('Error')}b.innerText='↻ Scan Live';b.disabled=false}
function buildSectors(){const m={};data.forEach(s=>{if(!m[s.sector])m[s.sector]=[];m[s.sector].push(s.change_pct)});const sel=document.getElementById('secSel');sel.innerHTML='<option value="ALL">All sectors</option>';const arr=Object.keys(m).map(k=>{sel.innerHTML+=`<option value="${k}">${k}</option>`;return{n:k,a:(m[k].reduce((x,y)=>x+y,0)/m[k].length).toFixed(2)}}).sort((x,y)=>y.a-x.a);document.getElementById('secList').innerHTML=arr.slice(0,9).map(x=>`<div class="sec-row"><span>${x.n}</span><span style="color:${x.a>=0?'#059669':'#e11d48'}">${x.a>=0?'+':''}${x.a}%</span></div>`).join('')}
function r3(id,l,b){document.getElementById(id).innerHTML=l.map((s,i)=>`<div onclick='oc(${JSON.stringify(s)})' class="s-card ${b?'b':'r'}" style="display:block;padding:8px"><div style="display:flex;justify-content:space-between;font-size:10px;font-weight:900"><span>#${i+1} ${s.symbol}</span><span>Sc:${s.score}</span></div><div style="font-weight:900;font-size:13px;color:${b?'#047857':'#be123c'};margin:3px 0">₹${s.close} (${s.change_pct}%)</div><div style="font-size:10px;font-weight:700">Tgt:₹${s.target} | SL:₹${s.sl}</div></div>`).join('')}
function spark(candles,b){if(!candles||!candles.length)return '';const rc=candles.slice(-15),pr=rc.map(c=>c.close),mn=Math.min(...pr),mx=Math.max(...pr),rg=mx-mn||1,w=110,h=44;const pts=rc.map((c,i)=>`${((i/(rc.length-1))*w).toFixed(1)},${(h-((c.close-mn)/rg)*(h-6)-3).toFixed(1)}`).join(' ');return `<svg width="${w}" height="${h}"><polyline fill="none" stroke="${b?'#059669':'#e11d48'}" stroke-width="2" points="${pts}"/><line x1="0" y1="${h/2}" x2="${w}" y2="${h/2}" stroke="#2563eb" stroke-width="1" stroke-dasharray="2,2"/></svg>`}
function draw(){const q=document.getElementById('q').value.toUpperCase(),sec=document.getElementById('secSel').value;const f=data.filter(s=>(flt=='ALL'||s.trend==flt)&&(sec=='ALL'||s.sector==sec)&&(s.symbol.includes(q)||s.sector.includes(q)));document.getElementById('tiles').innerHTML=f.slice(0,20).map(s=>{const b=s.trend=='BULLISH';return`<div onclick='oc(${JSON.stringify(s)})' class="tile ${b?'b':'r'}"><div style="display:flex;justify-content:space-between;font-weight:900;font-size:11px"><span>${s.symbol}</span><span>${s.score}</span></div><div style="font-weight:800;font-size:12px;color:${b?'#059669':'#e11d48'}">${s.change_pct>0?'+':''}${s.change_pct}%</div><div style="font-size:9px;color:#64748b;margin-top:2px">₹${s.close} • VWAP ₹${s.vwap}</div></div>`}).join('');document.getElementById('cards').innerHTML=f.map(s=>{const b=s.trend=='BULLISH';const ob=b?(s.bull_ob?s.bull_ob.low+'-'+s.bull_ob.high:s.sl):(s.bear_ob?s.bear_ob.low+'-'+s.bear_ob.high:s.sl);return`<div onclick='oc(${JSON.stringify(s)})' class="s-card ${b?'b':'r'}"><div style="flex:1"><div style="display:flex;justify-content:space-between;align-items:center"><div style="display:flex;align-items:center;gap:8px"><span class="badge" style="background:${b?'#059669':'#e11d48'}">${s.symbol.slice(0,2)}</span><div><div style="font-weight:900;font-size:13px">${s.symbol} <span style="font-size:9px;color:#64748b">${s.sector}</span></div><div style="font-size:11px;color:#475569">₹${s.close} • Vol: <b>${s.vol_ratio}x</b></div></div></div><span class="score-ring" style="border:1.5px solid ${b?'#10b981':'#f43f5e'};color:${b?'#047857':'#be123c'}">${s.score}</span></div><div style="margin-top:8px;display:flex;align-items:center;gap:8px"><span style="background:${b?'#10b981':'#f43f5e'};color:#fff;padding:2px 6px;border-radius:4px;font-size:9px;font-weight:900">${s.trend}</span><span style="font-weight:900;font-size:15px;color:${b?'#047857':'#be123c'}">${s.change_pct>0?'+':''}${s.change_pct}%</span><span style="font-size:10px;background:rgba(255,255,255,0.8);padding:2px 6px;border-radius:4px;font-weight:700;margin-left:auto">Qty: ${s.qty}</span></div><div style="margin-top:6px;padding-top:6px;border-top:1px solid rgba(0,0,0,0.08);font-size:10px;font-weight:800;color:${b?'#065f46':'#9f1239'}">Order Block Zone: ₹${ob}</div></div><div class="chart-box"><div>${spark(s.candles,b)}<div style="font-size:8px;text-align:center;color:#94a3b8;font-weight:700">Click for OB Chart</div></div><div><div class="lvl lvl-t"><span>TGT</span><span>₹${s.target}</span></div><div class="lvl lvl-v"><span>VWAP</span><span>₹${s.vwap}</span></div><div class="lvl lvl-s"><span>SL</span><span>₹${s.sl}</span></div></div></div></div>`}).join('')}
function oc(s){document.getElementById('cm').classList.add('open');document.getElementById('mt').innerText=`${s.symbol} (₹${s.close}) — Order Block & Institutional VWAP`;const box=document.getElementById('cbx');box.innerHTML='';const c=LightweightCharts.createChart(box,{width:box.clientWidth,height:400});const cs=c.addCandlestickSeries({upColor:'#10b981',downColor:'#ef4444'});cs.setData(s.candles);const vs=c.addLineSeries({color:'#2563eb',lineWidth:2});vs.setData(s.vwap_line);if(s.bull_ob){cs.createPriceLine({price:s.bull_ob.low,color:'#059669',lineWidth:2,title:'BULL OB'})}if(s.bear_ob){cs.createPriceLine({price:s.bear_ob.high,color:'#e11d48',lineWidth:2,title:'BEAR OB'})}c.timeScale().fitContent()}
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_UI
