# -*- coding: utf-8 -*-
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
DEFAULT_TEXT = "\n".join(f"{t}: {', '.join(map(str, m))}" for t, m in DEFAULT_WATCH.items())


@st.cache_data(ttl=3600, show_spinner=False)
def load(ticker):
    d = yf.download(ticker, start="2022-01-01", auto_adjust=True, progress=False)
    return d.dropna()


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


def scan_one(t, mas, max_gap=5):
    """回傳 dict:problem(資料問題)或 rows/acts/close/date。"""
    d = load(t)
    if len(d) < 5:
        return {"ticker": t, "problem": f"{t} 讀取失敗"}
    c, v = d["Close"].squeeze(), d["Volume"].squeeze()
    has_vol = v.fillna(0).tail(60).sum() > 0
    last = c.index[-1]
    gap = int(c.index.to_series().diff().dt.days.tail(30).max())
    today = pd.Timestamp.today().normalize()
    if (today - last).days > 5 or gap > max_gap:
        return {"ticker": t, "problem": f"{t} 資料過期或有缺口(最近 {last.date()},最大間隔 {gap} 天)"}

    out = {"ticker": t, "close": float(c.iloc[-1]), "date": last.date(),
           "has_vol": has_vol, "rows": [], "acts": []}
    for n in mas:
        ma = c.rolling(n).mean()
        if len(c) < n + 5 or pd.isna(ma.iloc[-1]):
            out["rows"].append({"均線": f"MA{n}", "位置": "-", "距離": "-", "訊號": "資料不足"})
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
            tip = "今日突破→先買50%,明天看續漲"
            out["acts"].append(("買進/加碼", f"{tag} 先買50%"))
        elif prev == 0.5 and pos == 0.5:
            tip = "突破後仍貼近均線(<0.5%)→暫不判定,明天再看"
            out["acts"].append(("觀察", f"{tag} 暫不判定,明天再看"))
        elif prev == 0.5 and pos > 0.5:
            tip = ("第3天" if day3 else "昨日突破,今日") + f"確認→持有{int(pos*100)}%"
            out["acts"].append(("買進/加碼", f"{tag} 加碼到{int(pos*100)}%"))
        elif prev == 0.5 and pos == 0:
            tip = "第3天仍未續漲→假突破,出場" if day3 else "昨日突破,今日假突破→出場"
            out["acts"].append(("賣出/出場", f"{tag} 假突破,出場"))
        elif prev > 0 and pos == 0:
            tip = "昨日下跌,今日續跌→賣出"
            out["acts"].append(("賣出/出場", f"{tag} 續跌確認,賣出"))
        elif pos > 0 and dn_t:
            tip = "均線下方下跌→觀察,明天續跌才賣"
            out["acts"].append(("觀察", f"{tag} 明天續跌才賣"))
        elif pos > 0 and dn_y and c.iloc[-1] >= c.iloc[-2]:
            tip = "昨日下跌,今日反彈→續抱"
        elif pos == 0:
            tip = "空手"
        else:
            tip = f"持有{int(pos*100)}%"
        out["rows"].append({
            "均線": f"MA{n}",
            "位置": "站上" if above.iloc[-1] else "跌破",
            "距離": f"{dist:+.1f}%",
            "訊號": tip,
        })
    return out


st.title("📈 均線訊號掃描")
st.caption("每行格式「代號: 均線1, 均線2」,例如 MU: 22, 49, 62。台股請加 .TW(如 2330.TW)。")

with st.expander("觀察清單(可自行修改,重新整理後會恢復預設)"):
    text = st.text_area("清單", DEFAULT_TEXT, height=300, label_visibility="collapsed")
verbose = st.checkbox("顯示所有股票明細(預設只顯示今天有訊號的)")

if st.button("開始掃描", type="primary"):
    watch = parse_watch(text)
    if not watch:
        st.warning("請輸入至少一檔股票")
        st.stop()

    results, problems = [], []
    bar = st.progress(0.0, text="抓資料中...")
    for i, (t, mas) in enumerate(watch.items()):
        try:
            r = scan_one(t, mas)
        except Exception:
            r = {"ticker": t, "problem": f"{t} 讀取失敗"}
        if "problem" in r:
            problems.append(r["problem"])
        else:
            results.append(r)
        bar.progress((i + 1) / len(watch), text=f"已處理 {i + 1} / {len(watch)}:{t}")
    bar.empty()

    st.subheader("今日摘要")
    for k in ["買進/加碼", "賣出/出場", "觀察"]:
        items = [x for r in results for (kind, x) in r["acts"] if kind == k]
        st.write(f"**{k}:** " + ("、".join(items) if items else "無"))
    st.write(f"已掃描 {len(watch) - len(problems)} / {len(watch)} 檔")
    st.caption("訊號僅供參考,隔天開盤價可能與收盤價不同。")

    if problems:
        with st.expander(f"⚠ 資料問題({len(problems)} 檔今天沒有訊號)"):
            for p in problems:
                st.write(p)

    st.subheader("明細")
    shown = 0
    for r in results:
        if not (verbose or r["acts"]):
            continue
        shown += 1
        note = "" if r["has_vol"] else "  [無成交量,量能略過]"
        st.markdown(f"**{r['ticker']}**  收盤 {r['close']:.2f} ({r['date']}){note}")
        st.dataframe(pd.DataFrame(r["rows"]), hide_index=True, use_container_width=True)
    if shown == 0:
        st.info("今天沒有任何股票出現訊號。勾選上方「顯示所有股票明細」可看全部。")
