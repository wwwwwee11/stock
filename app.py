# -*- coding: utf-8 -*-
import html
import json
import math
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import numpy as np
import requests
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="均線訊號掃描", page_icon="📈", layout="wide")

DEFAULT_WATCH = {
    "AAPL": [19, 58], "NVDA": [24], "MSFT": [25, 76], "TSLA": [24, 53],
    "GOOGL": [26, 55, 89], "AMZN": [19, 29, 47], "META": [24, 69],
    "INTC": [27], "ORCL": [19, 30], "AMD": [25, 32, 104], "ARM": [20, 70],
    "ADBE": [18, 25, 63], "PLTR": [20], "HOOD": [23, 62], "ASML": [24, 51],
    "NFLX": [23, 65], "COST": [18, 56], "NVO": [26, 57], "MP": [24, 50],
    "WDC": [25, 48], "MU": [22, 49, 62], "SNDK": [25, 55], "RKLB": [25, 58],
    "AAOI": [28, 51], "MRVL": [25], "QCOM": [17, 73], "BTC-USD": [24, 54],
    "COIN": [20, 63], "CRCL": [27], "MSTR": [21, 58], "BJ": [23, 70],
    "QID": [23], "PSQ": [18, 60], "DXD": [19], "DOG": [24, 60],
    "^IXIC": [29, 102], "^SOX": [23, 58, 108], "^GSPC": [23, 60], "^DJI": [23],
    "2330.TW": [25, 64], "2317.TW": [18, 57], "2382.TW": [17, 57],
    "3231.TW": [20, 53], "1802.TW": [23, 58], "GC=F": [28],
}
NAMES = {
    "^IXIC": "NASDAQ", "^SOX": "費半 SOX", "^GSPC": "S&P 500", "^DJI": "道瓊",
    "BTC-USD": "比特幣", "GC=F": "黃金", "2330.TW": "台積電", "2317.TW": "鴻海",
    "2382.TW": "廣達", "3231.TW": "緯創", "1802.TW": "台玻",
}
DEFAULT_TEXT = "\n".join(f"{t}: {', '.join(map(str, m))}" for t, m in DEFAULT_WATCH.items())
CACHE_SECONDS = 3600

# ---------- 外觀 ----------
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1200px;}
#MainMenu, footer {visibility: hidden;}
.hero {
  padding: 26px 28px; border-radius: 18px; margin-bottom: 18px;
  background: radial-gradient(circle at 0% 0%, rgba(34,197,94,.22), transparent 45%),
              radial-gradient(circle at 100% 100%, rgba(59,130,246,.20), transparent 45%),
              #111827;
  border: 1px solid #1f2937;
}
.hero h1 {margin: 0; font-size: 2.1rem; letter-spacing: .5px;}
.hero p {margin: 6px 0 0; color: #9ca3af;}
.mcard {
  border-radius: 16px; padding: 18px 20px; background: #111827;
  border: 1px solid #1f2937; height: 100%;
}
.mcard .label {color: #9ca3af; font-size: .9rem;}
.mcard .num {font-size: 2.4rem; font-weight: 800; line-height: 1.1; margin-top: 4px;}
.mcard.buy .num {color: #4ade80;} .mcard.sell .num {color: #f87171;}
.mcard.watch .num {color: #fbbf24;} .mcard.all .num {color: #e5e7eb;}
.mcard.buy {border-top: 3px solid #22c55e;} .mcard.sell {border-top: 3px solid #ef4444;}
.mcard.watch {border-top: 3px solid #f59e0b;} .mcard.all {border-top: 3px solid #3b82f6;}
.pill {
  display: inline-block; padding: 4px 11px; margin: 3px 4px 3px 0;
  border-radius: 999px; font-size: .85rem; font-weight: 600; white-space: nowrap;
}
.pill.buy {background: rgba(34,197,94,.14); color: #4ade80; border: 1px solid rgba(34,197,94,.4);}
.pill.sell {background: rgba(239,68,68,.14); color: #f87171; border: 1px solid rgba(239,68,68,.4);}
.pill.watch {background: rgba(245,158,11,.14); color: #fbbf24; border: 1px solid rgba(245,158,11,.4);}
.pill.hold {background: rgba(59,130,246,.14); color: #60a5fa; border: 1px solid rgba(59,130,246,.4);}
.pill.flat {background: rgba(156,163,175,.10); color: #9ca3af; border: 1px solid rgba(156,163,175,.3);}
.scard {
  border-radius: 16px; padding: 16px 18px 10px; margin: 10px 0 4px;
  background: #111827; border: 1px solid #1f2937;
}
.scard .top {display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 6px;}
.scard .tk {font-size: 1.25rem; font-weight: 800;}
.scard .nm {color: #9ca3af; margin-left: 8px; font-size: .95rem;}
.scard .px {font-size: 1.15rem; font-weight: 700;}
.scard .dt {color: #6b7280; font-size: .85rem; margin-left: 8px;}
.scard .chg.up {color: #4ade80;} .scard .chg.dn {color: #f87171;}
table.sig {width: 100%; border-collapse: collapse; margin-top: 10px;}
table.sig td {padding: 9px 6px; border-top: 1px solid #1f2937; font-size: .95rem;}
table.sig td.ma {color: #d1d5db; font-weight: 700; width: 18%;}
table.sig td.pos.up, table.sig td.dist.up {color: #4ade80;}
table.sig td.pos.dn, table.sig td.dist.dn {color: #f87171;}
.note {color: #6b7280; font-size: .85rem; margin-top: 6px;}
.indrow {display: flex; gap: 14px; flex-wrap: wrap; margin: 10px 0 6px;}
.indbox {flex: 1; min-width: 240px; background: #0b1220; border: 1px solid #1f2937;
  border-radius: 12px; padding: 10px 12px;}
.indh {display: flex; align-items: center; gap: 8px; color: #9ca3af; font-size: .85rem; font-weight: 700;}
.indh b {color: #e5e7eb; font-size: 1.05rem;}
.indv {color: #d1d5db; font-size: .9rem; margin-top: 6px;}
.rsibar {position: relative; height: 8px; border-radius: 4px; margin-top: 10px;
  background: linear-gradient(90deg, #3b82f6 0 30%, #374151 30% 70%, #f59e0b 70% 100%);}
.rsimark {position: absolute; top: -4px; width: 4px; height: 16px; background: #e5e7eb;
  border-radius: 2px; transform: translateX(-50%);}
.rsiscale {position: relative; height: 14px; font-size: .7rem; color: #6b7280;}
.rsiscale span {position: absolute; transform: translateX(-50%);}
.rsiscale span:nth-child(1) {left: 0; transform: none;} .rsiscale span:nth-child(2) {left: 30%;}
.rsiscale span:nth-child(3) {left: 70%;} .rsiscale span:nth-child(4) {right: 0; transform: none;}
.section-title {font-size: 1.3rem; font-weight: 800; margin: 22px 0 6px;}
</style>
""", unsafe_allow_html=True)


# ---------- 抓資料 ----------
@st.cache_resource
def data_store():
    return {}  # ticker -> (抓取時間, DataFrame);只存成功的資料


def _extract(raw, t):
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        if t in raw.columns.get_level_values(0):
            d = raw[t]
        elif t in raw.columns.get_level_values(1):
            d = raw.xs(t, axis=1, level=1)
        else:
            return None
    else:
        d = raw
    d = d.dropna()
    return d if len(d) >= 5 else None


def _yf_error(t):
    try:
        return str(yf.shared._ERRORS.get(t, "")).strip()
    except Exception:
        return ""


def get_data(tickers, status=None):
    store = data_store()
    now = time.time()
    need = [t for t in tickers if t not in store or now - store[t][0] > CACHE_SECONDS]
    errors = {}
    if need:
        if status:
            status.write(f"向 Yahoo 抓 {len(need)} 檔資料(一次批次)...")
        try:
            raw = yf.download(need, start="2022-01-01", auto_adjust=True,
                              progress=False, group_by="ticker", threads=False)
            batch_err = ""
        except Exception as e:
            raw, batch_err = None, f"{type(e).__name__}: {e}"
        failed = []
        for t in need:
            d = _extract(raw, t)
            if d is None:
                failed.append(t)
            else:
                store[t] = (time.time(), d)
        for i, t in enumerate(failed):
            if status:
                status.write(f"重試 {t}({i + 1}/{len(failed)})...")
            time.sleep(1)
            try:
                d = _extract(yf.download(t, start="2022-01-01", auto_adjust=True,
                                         progress=False), t)
                err = _yf_error(t)
            except Exception as e:
                d, err = None, f"{type(e).__name__}: {e}"
            if d is None:
                errors[t] = err or batch_err or "Yahoo 沒有回傳資料(可能被限流,稍後再試)"
            else:
                store[t] = (time.time(), d)
    data = {t: store[t][1] for t in tickers if t in store}
    return data, errors


# ---------- 規則 ----------
def scale2(c, v, n, aux_pos=0.75, vw=10, vm=1.0, small=0.005):
    ma = c.rolling(n).mean()
    va = v.rolling(vw).mean().shift(1)
    above = c > ma
    ok = ma.shift(1).notna()
    up = (above & ~above.shift(1, fill_value=False) & ok).values
    below = (~above & ok).values
    ab = above.values
    cv, vv, vav, mv = c.values, v.values, va.values, ma.values
    state = np.zeros(len(c))
    pos = 0.0
    stage = None
    for i in range(1, len(c)):
        if stage == "up":
            if cv[i] > cv[i - 1]:
                pos = 1.0 if vv[i] > vm * vav[i] else aux_pos
                stage = None
            elif ab[i] and (cv[i] / mv[i] - 1) < small:
                stage = "up2"
            else:
                pos = 0.0
                stage = None
        elif stage == "up2":
            if cv[i] > cv[i - 1] and ab[i]:
                pos = 1.0 if vv[i] > vm * vav[i] else aux_pos
            else:
                pos = 0.0
            stage = None
        elif stage == "dn":
            if cv[i] < cv[i - 1]:
                pos = 0.0
            stage = None
        if stage is None:
            if pos == 0 and up[i]:
                pos, stage = 0.5, "up"
            elif pos > 0 and below[i] and cv[i] < cv[i - 1]:
                stage = "dn"
        state[i] = pos
    return pd.Series(state, index=c.index)


def parse_watch(text):
    watch = {}
    for line in text.strip().splitlines():
        if ":" not in line:
            continue
        t, mas = line.split(":", 1)
        nums = [int(x) for x in mas.replace("，", ",").split(",") if x.strip().isdigit()]
        if t.strip() and nums:
            watch[t.strip().upper()] = nums
    return watch


def scan_one(t, mas, d, max_gap=5):
    c, v = d["Close"].squeeze(), d["Volume"].squeeze()
    has_vol = v.fillna(0).tail(60).sum() > 0
    last = c.index[-1]
    gap = int(c.index.to_series().diff().dt.days.tail(30).max())
    today = pd.Timestamp.today().normalize()
    if (today - last).days > 5 or gap > max_gap:
        return {"ticker": t, "problem": f"{t} 資料過期或有缺口(最近 {last.date()},最大間隔 {gap} 天)"}

    chart = pd.DataFrame({"收盤": c})
    out = {"ticker": t, "close": float(c.iloc[-1]), "chg": float((c.iloc[-1] / c.iloc[-2] - 1) * 100),
           "date": last.date(), "has_vol": has_vol, "rows": [], "acts": []}
    for n in mas:
        ma = c.rolling(n).mean()
        chart[f"MA{n}"] = ma
        if len(c) < n + 5 or pd.isna(ma.iloc[-1]):
            out["rows"].append({"ma": f"MA{n}", "above": None, "dist": None, "tip": "資料不足", "kind": "flat"})
            continue
        above = c > ma
        s = scale2(c, v, n, aux_pos=0.75 if has_vol else 1.0)
        pos, prev = s.iloc[-1], s.iloc[-2]
        day3 = s.iloc[-3] == 0.5
        dist = (c.iloc[-1] / ma.iloc[-1] - 1) * 100
        dn_t = (not above.iloc[-1]) and c.iloc[-1] < c.iloc[-2]
        dn_y = (not above.iloc[-2]) and c.iloc[-2] < c.iloc[-3]
        tag = f"{t} MA{n}"
        if prev == 0 and pos == 0.5:
            tip, kind = "今日突破→先買50%,明天看續漲", "buy"
            out["acts"].append(("buy", f"{tag} 先買50%"))
        elif prev == 0.5 and pos == 0.5:
            tip, kind = "突破後仍貼近均線(<0.5%)→暫不判定,明天再看", "watch"
            out["acts"].append(("watch", f"{tag} 暫不判定"))
        elif prev == 0.5 and pos > 0.5:
            tip, kind = ("第3天" if day3 else "昨日突破,今日") + f"確認→持有{int(pos*100)}%", "buy"
            out["acts"].append(("buy", f"{tag} 加碼到{int(pos*100)}%"))
        elif prev == 0.5 and pos == 0:
            tip, kind = ("第3天仍未續漲→假突破,出場" if day3 else "昨日突破,今日假突破→出場"), "sell"
            out["acts"].append(("sell", f"{tag} 假突破出場"))
        elif prev > 0 and pos == 0:
            tip, kind = "昨日下跌,今日續跌→賣出", "sell"
            out["acts"].append(("sell", f"{tag} 續跌賣出"))
        elif pos > 0 and dn_t:
            tip, kind = "均線下方下跌→觀察,明天續跌才賣", "watch"
            out["acts"].append(("watch", f"{tag} 明天續跌才賣"))
        elif pos > 0 and dn_y and c.iloc[-1] >= c.iloc[-2]:
            tip, kind = "昨日下跌,今日反彈→續抱", "hold"
        elif pos == 0:
            tip, kind = "空手", "flat"
        else:
            tip, kind = f"持有{int(pos*100)}%", "hold"
        out["rows"].append({"ma": f"MA{n}", "above": bool(above.iloc[-1]), "dist": dist, "tip": tip, "kind": kind})
    out["chart"] = chart.tail(120)

    # 輔助指標(只顯示,不影響買賣規則)
    rsi = calc_rsi(c)
    dif, dea, hist = calc_macd(c)
    if dif.iloc[-1] > dea.iloc[-1] and dif.iloc[-2] <= dea.iloc[-2]:
        cross = "今日黃金交叉"
    elif dif.iloc[-1] < dea.iloc[-1] and dif.iloc[-2] >= dea.iloc[-2]:
        cross = "今日死亡交叉"
    else:
        cross = ""
    out["ind"] = {
        "rsi": float(rsi.iloc[-1]), "dif": float(dif.iloc[-1]), "dea": float(dea.iloc[-1]),
        "hist": float(hist.iloc[-1]), "hist_grow": abs(hist.iloc[-1]) > abs(hist.iloc[-2]),
        "cross": cross,
    }
    out["chart_rsi"] = pd.DataFrame({"RSI(14)": rsi}).tail(120)
    out["chart_macd"] = pd.DataFrame({"DIF": dif, "DEA": dea}).tail(120)
    out["chart_hist"] = pd.DataFrame({"柱狀體": hist}).tail(120)
    return out


# ---------- 畫面元件 ----------
def pills(items, kind):
    if not items:
        return '<span class="pill flat">無</span>'
    return "".join(f'<span class="pill {kind}">{html.escape(x)}</span>' for x in items)


def calc_rsi(c, n=14):
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def calc_macd(c, fast=12, slow=26, sig=9):
    dif = c.ewm(span=fast, adjust=False).mean() - c.ewm(span=slow, adjust=False).mean()
    dea = dif.ewm(span=sig, adjust=False).mean()
    return dif, dea, dif - dea


def rsi_zone(v):
    if v >= 70:
        return "超買", "watch"
    if v <= 30:
        return "超賣", "hold"
    return "中性", "flat"


def macd_state(ind):
    if ind["cross"]:
        return ind["cross"], "buy" if "黃金" in ind["cross"] else "sell"
    side = "多方(DIF 在 DEA 上)" if ind["dif"] > ind["dea"] else "空方(DIF 在 DEA 下)"
    return side, "flat"


def ind_html(ind):
    zone, zcls = rsi_zone(ind["rsi"])
    mtxt, mcls = macd_state(ind)
    trend = "擴大" if ind["hist_grow"] else "縮小"
    return f"""
<div class="indrow">
  <div class="indbox">
    <div class="indh">RSI(14)<b>{ind["rsi"]:.1f}</b><span class="pill {zcls}">{zone}</span></div>
    <div class="rsibar"><div class="rsimark" style="left:{min(max(ind["rsi"], 0), 100):.1f}%"></div></div>
    <div class="rsiscale"><span>0</span><span>30</span><span>70</span><span>100</span></div>
  </div>
  <div class="indbox">
    <div class="indh">MACD(12,26,9)<span class="pill {mcls}">{html.escape(mtxt)}</span></div>
    <div class="indv">DIF {ind["dif"]:.2f} ・ DEA {ind["dea"]:.2f} ・ 柱狀體 {ind["hist"]:+.2f}({trend})</div>
  </div>
</div>"""


def metric_card(label, num, kind):
    return f'<div class="mcard {kind}"><div class="label">{label}</div><div class="num">{num}</div></div>'


def stock_card(r):
    t = r["ticker"]
    name = NAMES.get(t, "")
    chg_cls = "up" if r["chg"] >= 0 else "dn"
    note = "" if r["has_vol"] else '<div class="note">此標的無成交量,量能條件略過</div>'
    rows = ""
    for x in r["rows"]:
        if x["above"] is None:
            pos_html, dist_html, pcls = "-", "-", ""
        else:
            pcls = "up" if x["above"] else "dn"
            pos_html = "站上" if x["above"] else "跌破"
            dist_html = f'{x["dist"]:+.1f}%'
        rows += (f'<tr><td class="ma">{x["ma"]}</td><td class="pos {pcls}">{pos_html}</td>'
                 f'<td class="dist {pcls}">{dist_html}</td>'
                 f'<td><span class="pill {x["kind"]}">{html.escape(x["tip"])}</span></td></tr>')
    return f"""
<div class="scard">
  <div class="top">
    <div><span class="tk">{html.escape(t)}</span><span class="nm">{html.escape(name)}</span></div>
    <div><span class="px">{r['close']:,.2f}</span>
      <span class="chg {chg_cls}"> {r['chg']:+.2f}%</span><span class="dt">{r['date']}</span></div>
  </div>
  <table class="sig">{rows}</table>{note}
  {ind_html(r["ind"]) if "ind" in r else ""}
</div>"""


def show_cards(rs, key):
    if not rs:
        st.info("這一類今天沒有股票。")
        return
    for r in rs:
        st.markdown(stock_card(r), unsafe_allow_html=True)
        with st.expander(f"{r['ticker']} 走勢圖・RSI・MACD(近 120 天)"):
            st.line_chart(r["chart"], height=260)
            if "chart_rsi" in r:
                st.caption("RSI(14):70 以上超買、30 以下超賣")
                st.line_chart(r["chart_rsi"], height=140)
                st.caption("MACD(12,26,9):DIF、DEA 與柱狀體")
                st.line_chart(r["chart_macd"], height=150)
                st.bar_chart(r["chart_hist"], height=110)


# ---------- 側邊欄 ----------
with st.sidebar:
    st.header("⚙️ 設定")
    st.caption("每行「代號: 均線1, 均線2」,台股加 .TW。修改後按掃描生效,重新整理會恢復預設。")
    text = st.text_area("觀察清單", DEFAULT_TEXT, height=420)
    if st.button("清除已存資料"):
        data_store().clear()
        st.session_state.pop("res", None)
        st.success("已清除,下次掃描會重新抓資料")

# ---------- 主畫面 ----------
now_tw = pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d %H:%M")
st.markdown(f"""
<div class="hero">
  <h1>📈 均線訊號掃描</h1>
  <p>突破確認・假突破過濾・跌破續跌出場 ｜ 現在時間 {now_tw}(台北)</p>
</div>""", unsafe_allow_html=True)

if st.button("🚀 開始掃描", type="primary", use_container_width=True):
    watch = parse_watch(text)
    if not watch:
        st.warning("請在左側清單輸入至少一檔股票")
        st.stop()
    with st.status("抓資料中...", expanded=False) as status:
        data, errors = get_data(tuple(watch.keys()), status)
        status.update(label=f"資料完成:{len(data)} / {len(watch)} 檔", state="complete")
    results, problems = [], []
    for t, mas in watch.items():
        if t not in data:
            problems.append(f"{t} 讀取失敗:{errors.get(t, '沒有資料')}")
            continue
        try:
            r = scan_one(t, mas, data[t])
        except Exception as e:
            r = {"ticker": t, "problem": f"{t} 計算失敗:{type(e).__name__}: {e}"}
        if "problem" in r:
            problems.append(r["problem"])
        else:
            results.append(r)
    st.session_state["res"] = {"results": results, "problems": problems, "total": len(watch)}

res = st.session_state.get("res")
if not res:
    st.info("按上方「開始掃描」取得最新訊號。美股建議在台灣時間早上收盤後掃描。")
    st.stop()

results, problems = res["results"], res["problems"]
acts = {k: [x for r in results for (kind, x) in r["acts"] if kind == k] for k in ["buy", "sell", "watch"]}

c1, c2, c3, c4 = st.columns(4)
c1.markdown(metric_card("買進 / 加碼", len(acts["buy"]), "buy"), unsafe_allow_html=True)
c2.markdown(metric_card("賣出 / 出場", len(acts["sell"]), "sell"), unsafe_allow_html=True)
c3.markdown(metric_card("觀察", len(acts["watch"]), "watch"), unsafe_allow_html=True)
c4.markdown(metric_card("已掃描", f"{res['total'] - len(problems)}/{res['total']}", "all"), unsafe_allow_html=True)

st.markdown('<div class="section-title">今日摘要</div>', unsafe_allow_html=True)
st.markdown(f"<div><b>🟢 買進/加碼</b> {pills(acts['buy'], 'buy')}</div>", unsafe_allow_html=True)
st.markdown(f"<div><b>🔴 賣出/出場</b> {pills(acts['sell'], 'sell')}</div>", unsafe_allow_html=True)
st.markdown(f"<div><b>🟡 觀察</b> {pills(acts['watch'], 'watch')}</div>", unsafe_allow_html=True)
ind_alerts = []
for r in results:
    ind = r.get("ind")
    if not ind:
        continue
    zone, zcls = rsi_zone(ind["rsi"])
    if zone != "中性":
        ind_alerts.append((f'{r["ticker"]} RSI {ind["rsi"]:.0f} {zone}', zcls))
    if ind["cross"]:
        ind_alerts.append((f'{r["ticker"]} MACD {ind["cross"]}', "buy" if "黃金" in ind["cross"] else "sell"))
alert_html = "".join(f'<span class="pill {k}">{html.escape(x)}</span>' for x, k in ind_alerts) \
    or '<span class="pill flat">無</span>'
st.markdown(f"<div><b>📊 指標提醒(輔助,不影響策略)</b> {alert_html}</div>", unsafe_allow_html=True)
st.caption("訊號僅供參考,不構成投資建議;隔天開盤價可能與收盤價不同。")

if problems:
    with st.expander(f"⚠️ 資料問題({len(problems)} 檔今天沒有訊號)"):
        for p in problems:
            st.write(p)

st.markdown('<div class="section-title">明細</div>', unsafe_allow_html=True)
has = lambda r, k: any(kind == k for kind, _ in r["acts"])
tab_buy, tab_sell, tab_watch, tab_sig, tab_all = st.tabs(
    ["🟢 買進", "🔴 出場", "🟡 觀察", "⚡ 全部訊號", "📋 全部股票"])
with tab_buy:
    show_cards([r for r in results if has(r, "buy")], "buy")
with tab_sell:
    show_cards([r for r in results if has(r, "sell")], "sell")
with tab_watch:
    show_cards([r for r in results if has(r, "watch")], "watch")
with tab_sig:
    show_cards([r for r in results if r["acts"]], "sig")
with tab_all:
    show_cards(results, "all")


# ================= AI 新聞分析 =================
EN_QUERY = {
    "^IXIC": "Nasdaq Composite", "^SOX": "Philadelphia Semiconductor Index", "^GSPC": "S&P 500",
    "^DJI": "Dow Jones", "BTC-USD": "Bitcoin", "GC=F": "gold price",
    "QID": "Nasdaq 100", "PSQ": "Nasdaq 100", "DXD": "Dow Jones", "DOG": "Dow Jones",
}
COMPANY = {
    "AAPL": ["Apple"], "NVDA": ["Nvidia"], "MSFT": ["Microsoft"], "TSLA": ["Tesla"],
    "GOOGL": ["Alphabet", "Google"], "AMZN": ["Amazon"], "META": ["Meta"], "INTC": ["Intel"],
    "ORCL": ["Oracle"], "AMD": ["AMD"], "ARM": ["Arm Holdings", "Arm"], "ADBE": ["Adobe"],
    "PLTR": ["Palantir"], "HOOD": ["Robinhood"], "ASML": ["ASML"], "NFLX": ["Netflix"],
    "COST": ["Costco"], "NVO": ["Novo Nordisk"], "MP": ["MP Materials"], "WDC": ["Western Digital"],
    "MU": ["Micron"], "SNDK": ["SanDisk"], "RKLB": ["Rocket Lab"], "AAOI": ["Applied Optoelectronics"],
    "MRVL": ["Marvell"], "QCOM": ["Qualcomm"], "COIN": ["Coinbase"], "CRCL": ["Circle"],
    "MSTR": ["Strategy", "MicroStrategy"], "BJ": ["BJ's"], "BTC-USD": ["Bitcoin", "BTC"],
    "GC=F": ["gold"], "^IXIC": ["Nasdaq"], "^SOX": ["semiconductor", "chip"], "^GSPC": ["S&P"],
    "^DJI": ["Dow"], "QID": ["Nasdaq"], "PSQ": ["Nasdaq"], "DXD": ["Dow"], "DOG": ["Dow"],
}
PREFERRED_MODELS = ["gemini-4-hydrogen", "gemini-flash-latest"]
SKIP_MODEL_WORDS = ("pro", "image", "tts", "embed", "live", "audio", "vision", "learnlm",
                    "gemma", "robotics", "computer", "exp", "preview", "aqa", "veo", "imagen")
AI_CACHE_SECONDS = 6 * 3600
AI_MAX_PER_RUN = 10
AI_DEFAULT_PICK = 5
AI_GAP_SECONDS = 4  # 免費額度每分鐘次數有限,每檔之間稍等


def get_secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


@st.cache_resource
def ai_store():
    return {"model": None, "models": None, "results": {}, "dead": set(), "no_think": set()}


def _google_news(t, limit=8):
    tw = t.endswith(".TW")
    if tw:
        q = f"{NAMES.get(t, t)} 股價"
    else:
        q = f'"{(COMPANY.get(t) or [EN_QUERY.get(t, t)])[0]}" stock' if t in COMPANY else f"{EN_QUERY.get(t, t)} stock"
    params = {"q": q, "hl": "zh-TW" if tw else "en-US", "gl": "TW" if tw else "US",
              "ceid": "TW:zh-Hant" if tw else "US:en"}
    try:
        r = requests.get("https://news.google.com/rss/search", params=params, timeout=10,
                         headers={"User-Agent": "Mozilla/5.0"})
        root = ET.fromstring(r.content)
    except Exception:
        return []
    out = []
    for it in list(root.iter("item"))[:limit]:
        date = ""
        try:
            date = parsedate_to_datetime(it.findtext("pubDate", "")).strftime("%Y-%m-%d")
        except Exception:
            pass
        out.append({"title": it.findtext("title", ""), "url": it.findtext("link", ""),
                    "source": it.findtext("source", "Google News"), "date": date, "summary": ""})
    return out


def _relevant(t, title):
    if t.endswith(".TW"):
        return True
    words = [t.replace("^", "").split("-")[0]] + COMPANY.get(t, [])
    low = title.lower()
    return any(w.lower() in low for w in words if len(w) >= 2)


def fetch_news(t, limit=8):
    items = []
    try:
        raw = yf.Ticker(t).news or []
    except Exception:
        raw = []
    for it in raw:
        c = it.get("content", it) if isinstance(it, dict) else {}
        title = c.get("title")
        if not title or not _relevant(t, title):
            continue
        url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
               or c.get("link", ""))
        source = (c.get("provider") or {}).get("displayName") or c.get("publisher", "")
        date = str(c.get("pubDate") or c.get("displayTime") or "")[:10]
        if not date and c.get("providerPublishTime"):
            date = pd.Timestamp(c["providerPublishTime"], unit="s").strftime("%Y-%m-%d")
        items.append({"title": title, "url": url, "source": source, "date": date,
                      "summary": str(c.get("summary") or c.get("description") or "")[:300]})
    if len(items) < 4:
        items += _google_news(t)
    seen, out = set(), []
    for x in items:
        if x["title"] and x["title"] not in seen:
            seen.add(x["title"])
            out.append(x)
    return out[:limit]


def list_models(key):
    store = ai_store()
    if store["models"] is not None:
        return store["models"]
    names = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         headers={"x-goog-api-key": key}, params={"pageSize": 200}, timeout=20)
        if r.status_code == 200:
            names = [m["name"].split("/", 1)[-1] for m in r.json().get("models", [])
                     if "generateContent" in m.get("supportedGenerationMethods", [])]
    except Exception:
        names = []
    store["models"] = names
    return names


def candidate_models(key):
    store = ai_store()
    pref = [m for m in [get_secret("GEMINI_MODEL", ""), store["model"]] + PREFERRED_MODELS if m]
    avail = list_models(key)
    if not avail:
        return [m for m in dict.fromkeys(pref) if m not in store["dead"]][:4]
    dead = store["dead"]
    avail = [m for m in avail if m not in dead]
    first = [m for m in dict.fromkeys(pref) if m in avail]
    rest = sorted((m for m in avail if m.startswith("gemini") and m not in first
                   and not any(w in m for w in SKIP_MODEL_WORDS)), reverse=True)
    rest = [m for m in rest if "lite" not in m] + [m for m in rest if "lite" in m]
    return (first + rest)[:4]


def _err_msg(r):
    try:
        msg = r.json().get("error", {}).get("message", "")
    except Exception:
        msg = r.text
    return " ".join(str(msg).split())[:120]


def _retry_delay(r):
    try:
        for d in r.json().get("error", {}).get("details", []):
            if "retryDelay" in d:
                return float(str(d["retryDelay"]).rstrip("s"))
    except Exception:
        pass
    return 20.0


def gemini_json(prompt, key):
    store = ai_store()
    errs, limited = [], 0
    models = candidate_models(key)
    for m in models:
        think = m not in store["no_think"]
        attempt = 0
        while attempt < 2:
            cfg = {"responseMimeType": "application/json", "temperature": 0.3}
            if think:
                cfg["thinkingConfig"] = {"thinkingLevel": "low"}  # 少想一點,回得比較快
            body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": cfg}
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    json=body, timeout=150)
            except Exception as e:
                errs.append(f"{m}: 連線失敗或逾時({type(e).__name__})")
                break
            if r.status_code == 400 and think and "think" in r.text.lower():
                store["no_think"].add(m)  # 這個模型不支援調整思考程度,改用預設再送一次
                think = False
                continue
            if r.status_code == 429:
                wait = _retry_delay(r)
                if attempt == 0 and wait <= 45:
                    time.sleep(wait + 1)
                    attempt += 1
                    continue
                limited += 1
                errs.append(f"{m}: 額度或速率限制")
                break
            if r.status_code in (500, 502, 503, 504):
                if attempt == 0:
                    time.sleep(5)
                    attempt += 1
                    continue
                errs.append(f"{m}: 伺服器忙碌(HTTP {r.status_code})")
                break
            if r.status_code in (401, 403) or (r.status_code == 400 and "api key" in r.text.lower()):
                raise RuntimeError("API 金鑰無效或沒有權限,請檢查 Secrets 裡的 GEMINI_API_KEY")
            if r.status_code == 404:
                store["dead"].add(m)  # 這個模型不能用,之後直接跳過
                errs.append(f"{m}: 模型不可用")
                break
            if r.status_code != 200:
                errs.append(f"{m}: HTTP {r.status_code} {_err_msg(r)}")
                break
            try:
                parts = r.json()["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                data = json.loads(text)
            except Exception as e:
                errs.append(f"{m}: 回應格式無法解析({type(e).__name__})")
                break
            store["model"] = m
            return data, m
    if limited and limited == len(models):
        raise RuntimeError("Gemini 免費額度用完或請求太快,請過幾分鐘再試(或改少選幾檔)")
    raise RuntimeError(";".join(errs[-3:]) or "沒有可用的模型")


def analyze(r, key):
    t = r["ticker"]
    news = fetch_news(t)
    if not news:
        return {"score": 0, "label": "中性", "summary": "找不到近期新聞。", "themes": [],
                "impact": "", "news": [], "model": ""}
    signals = ";".join(f'{x["ma"]} {x["tip"]}' for x in r["rows"])
    lines = "\n".join(f'{i + 1}. [{x["date"]}][{x["source"]}] {x["title"]}'
                      + (f' — {x["summary"]}' if x["summary"] else "") for i, x in enumerate(news))
    prompt = f"""你是股票新聞分析師。以下是 {t}({NAMES.get(t, t)})最近的新聞與技術面訊號。
只根據這些新聞,判斷對股價的短期影響,全部用繁體中文,輸出 JSON,格式:
{{"score": -100 到 100 的整數(負數偏空、正數偏多), "label": "偏多" 或 "偏空" 或 "中性",
"summary": "2 到 3 句,說明最近發生什麼事",
"themes": ["最多 4 個關鍵主題,每個不超過 8 個字"],
"impact": "1 到 2 句,對股價可能的影響與要留意的風險"}}
新聞不足以判斷時,score 給 0、label 給中性,並在 summary 說明。不要給買賣建議。
技術面:{signals}
收盤 {r["close"]:.2f},當日漲跌 {r["chg"]:+.2f}%
{ind_text(r)}
新聞:
{lines}"""
    data, model = gemini_json(prompt, key)
    try:
        score = int(round(float(data.get("score", 0))))
    except Exception:
        score = 0
    score = max(-100, min(100, score))
    return {"score": score, "label": str(data.get("label", "中性")),
            "summary": str(data.get("summary", "")), "themes": [str(x) for x in data.get("themes", [])][:4],
            "impact": str(data.get("impact", "")), "news": news, "model": model}


def gauge_svg(score, uid):
    s = max(-100, min(100, score))
    ang = math.pi * (1 - (s + 100) / 200)
    x, y = 100 + 66 * math.cos(ang), 100 - 66 * math.sin(ang)
    return f"""<svg viewBox="0 0 200 112" width="190" height="106">
<defs><linearGradient id="g{uid}" x1="0" x2="1">
<stop offset="0" stop-color="#ef4444"/><stop offset=".5" stop-color="#f59e0b"/><stop offset="1" stop-color="#22c55e"/>
</linearGradient></defs>
<path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#g{uid})" stroke-width="14" stroke-linecap="round"/>
<line x1="100" y1="100" x2="{x:.1f}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="4" stroke-linecap="round"/>
<circle cx="100" cy="100" r="7" fill="#e5e7eb"/></svg>"""


def ind_text(r):
    ind = r.get("ind")
    if not ind:
        return ""
    return (f'RSI(14) {ind["rsi"]:.1f}({rsi_zone(ind["rsi"])[0]});'
            f'MACD DIF {ind["dif"]:.2f} / DEA {ind["dea"]:.2f} / 柱狀體 {ind["hist"]:+.2f},'
            f'{macd_state(ind)[0]}')


def rsi_gauge_svg(v, uid):
    v = min(max(v, 0), 100)
    ang = math.pi * (1 - v / 100)
    x, y = 100 + 66 * math.cos(ang), 100 - 66 * math.sin(ang)

    def arc(a0, a1, color):
        p0 = (100 + 80 * math.cos(math.pi * (1 - a0 / 100)), 100 - 80 * math.sin(math.pi * (1 - a0 / 100)))
        p1 = (100 + 80 * math.cos(math.pi * (1 - a1 / 100)), 100 - 80 * math.sin(math.pi * (1 - a1 / 100)))
        return (f'<path d="M{p0[0]:.1f} {p0[1]:.1f} A80 80 0 0 1 {p1[0]:.1f} {p1[1]:.1f}" fill="none" '
                f'stroke="{color}" stroke-width="14"/>')
    return f"""<svg viewBox="0 0 200 112" width="190" height="106">
{arc(0, 30, "#3b82f6")}{arc(30, 70, "#4b5563")}{arc(70, 100, "#f59e0b")}
<line x1="100" y1="100" x2="{x:.1f}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="4" stroke-linecap="round"/>
<circle cx="100" cy="100" r="7" fill="#e5e7eb"/></svg>"""


def rsi_block(r, uid):
    ind = r.get("ind")
    if not ind:
        return ""
    zone, zcls = rsi_zone(ind["rsi"])
    color = {"watch": "#fbbf24", "hold": "#60a5fa", "flat": "#d1d5db"}[zcls]
    return f"""<div class="aigauge">{rsi_gauge_svg(ind["rsi"], f"r{uid}")}
      <div class="aiscore" style="color:{color}">{ind["rsi"]:.0f}</div>
      <div class="ailabel" style="color:{color}">RSI {zone}</div></div>"""


def macd_line(r):
    ind = r.get("ind")
    if not ind:
        return ""
    mtxt, mcls = macd_state(ind)
    return (f'<div class="aih">📊 MACD</div><div><span class="pill {mcls}">{html.escape(mtxt)}</span>'
            f' DIF {ind["dif"]:.2f} ・ DEA {ind["dea"]:.2f} ・ 柱狀體 {ind["hist"]:+.2f}'
            f'({"擴大" if ind["hist_grow"] else "縮小"})</div>')


def ai_card(r, a, uid):
    kind = "buy" if a["score"] > 15 else "sell" if a["score"] < -15 else "watch"
    color = {"buy": "#4ade80", "sell": "#f87171", "watch": "#fbbf24"}[kind]
    sig = "".join(f'<span class="pill {x["kind"]}">{html.escape(x["ma"])} {html.escape(x["tip"])}</span>'
                  for x in r["rows"] if x["kind"] != "flat")
    themes = "".join(f'<span class="pill hold">#{html.escape(x)}</span>' for x in a["themes"])
    return f"""
<div class="scard">
  <div class="top"><div><span class="tk">{html.escape(r["ticker"])}</span>
  <span class="nm">{html.escape(NAMES.get(r["ticker"], ""))}</span></div>
  <div><span class="px">{r["close"]:,.2f}</span><span class="chg {"up" if r["chg"] >= 0 else "dn"}"> {r["chg"]:+.2f}%</span></div></div>
  <div class="aiwrap">
    <div class="aigauge">{gauge_svg(a["score"], uid)}
      <div class="aiscore" style="color:{color}">{a["score"]:+d}</div>
      <div class="ailabel" style="color:{color}">新聞面 {html.escape(a["label"])}</div></div>
    {rsi_block(r, uid)}
    <div class="aitext">
      <div class="aih">📰 發生什麼事</div><div>{html.escape(a["summary"])}</div>
      <div class="aih">📈 可能影響</div><div>{html.escape(a["impact"])}</div>
      <div style="margin-top:8px">{themes}</div>
      <div class="aih">⚙️ 均線訊號</div><div>{sig or '<span class="pill flat">空手</span>'}</div>
      {macd_line(r)}
    </div>
  </div>
</div>"""


st.markdown("""<style>
.aiwrap {display:flex; gap:18px; flex-wrap:wrap; margin-top:10px;}
.aigauge {text-align:center; min-width:190px;}
.aiscore {font-size:2rem; font-weight:800; margin-top:-8px;}
.ailabel {font-weight:700;}
.aitext {flex:1; min-width:260px; color:#d1d5db; line-height:1.6;}
.aih {color:#9ca3af; font-size:.85rem; font-weight:700; margin:10px 0 2px;}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="section-title">🤖 AI 新聞分析</div>', unsafe_allow_html=True)
gkey = str(get_secret("GEMINI_API_KEY", "")).strip().strip('"').strip("“”").strip()
if not gkey:
    st.info("還沒設定 Gemini API 金鑰。到「Manage app」→「⋮」→「Settings」→「Secrets」貼上:"
            '`GEMINI_API_KEY = "你的金鑰"`,儲存後重新整理。')
else:
    by_t = {r["ticker"]: r for r in results}
    default = [r["ticker"] for r in results if r["acts"]][:AI_DEFAULT_PICK]
    pick = st.multiselect(f"選要分析的股票(預設是今天有訊號的,一次最多 {AI_MAX_PER_RUN} 檔)",
                          list(by_t), default=default, max_selections=AI_MAX_PER_RUN)
    go = st.button("🤖 分析新聞", use_container_width=True)
    store = ai_store()["results"]
    if go and pick:
        for t in pick:
            if t in store and store[t][0] == 0:
                del store[t]  # 上次失敗的清掉,這次重試
        bar = st.progress(0.0, text="分析中...")
        for i, t in enumerate(pick):
            hit = store.get(t)
            if not hit or time.time() - hit[0] > AI_CACHE_SECONDS:
                bar.progress(i / len(pick), text=f"抓新聞、AI 分析中:{t}({i + 1}/{len(pick)})")
                try:
                    store[t] = (time.time(), analyze(by_t[t], gkey))
                except Exception as e:
                    store[t] = (0, {"error": str(e).replace(gkey, "***") if gkey else str(e)})
                    if "額度" in str(e) or "金鑰" in str(e):
                        st.error(str(e))
                        break
                if i < len(pick) - 1:
                    time.sleep(AI_GAP_SECONDS)
        bar.empty()
    shown = [t for t in pick if t in store]
    if not shown:
        st.caption("選好股票後按「分析新聞」。同一檔 6 小時內重按會直接用上次的結果,節省額度。")
    for i, t in enumerate(shown):
        a = store[t][1]
        if "error" in a:
            st.warning(f"{t} 分析失敗:{a['error']}")
            continue
        st.markdown(ai_card(by_t[t], a, i), unsafe_allow_html=True)
        with st.expander(f"{t} 新聞來源({len(a['news'])} 則)"):
            for n in a["news"]:
                meta = " · ".join(x for x in [n["date"], n["source"]] if x)
                st.markdown(f"- [{n['title']}]({n['url']})  \n  <span style='color:#6b7280'>{html.escape(meta)}</span>",
                            unsafe_allow_html=True)
    if shown:
        used = next((store[t][1].get("model") for t in shown if store[t][1].get("model")), "")
        st.caption(f"AI 摘要由 Gemini({used})根據新聞標題產生,可能有誤,僅供參考,不構成投資建議。")
