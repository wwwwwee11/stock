# -*- coding: utf-8 -*-
import html
import time

import numpy as np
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
    return out


# ---------- 畫面元件 ----------
def pills(items, kind):
    if not items:
        return '<span class="pill flat">無</span>'
    return "".join(f'<span class="pill {kind}">{html.escape(x)}</span>' for x in items)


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
</div>"""


def show_cards(rs, key):
    if not rs:
        st.info("這一類今天沒有股票。")
        return
    for r in rs:
        st.markdown(stock_card(r), unsafe_allow_html=True)
        with st.expander(f"{r['ticker']} 走勢圖(近 120 天)"):
            st.line_chart(r["chart"], height=260)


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
