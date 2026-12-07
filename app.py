# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="均線訊號掃描", page_icon="📈", layout="wide")

DEFAULT_WATCH = "MU: 22, 49, 62\nAMD: 25, 32, 104\n^SOX: 23, 58, 108\nINTC: 27"


@st.cache_data(ttl=3600, show_spinner=False)
def load(ticker):
    d = yf.download(ticker, start="2022-01-01", auto_adjust=True, progress=False)
    return d.dropna()


def scale2(c, v, n, aux_pos=0.75, vw=10, vm=1.0):
    ma = c.rolling(n).mean()
    va = v.rolling(vw).mean().shift(1)
    above = c > ma
    ok = ma.shift(1).notna()
    up = (above & ~above.shift(1, fill_value=False) & ok).values
    below = (~above & ok).values
    cv, vv, vav = c.values, v.values, va.values
    state = np.zeros(len(c))
    pos = 0.0
    stage = None
    for i in range(1, len(c)):
        if stage == "up":
            if cv[i] > cv[i - 1]:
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
    d = load(t)
    if len(d) < 5:
        return {"ticker": t, "error": "抓不到資料"}
    c, v = d["Close"].squeeze(), d["Volume"].squeeze()
    has_vol = v.fillna(0).tail(60).sum() > 0
    last = c.index[-1]
    gap = int(c.index.to_series().diff().dt.days.tail(30).max())
    out = {
        "ticker": t,
        "close": float(c.iloc[-1]),
        "date": last.date(),
        "has_vol": has_vol,
        "rows": [],
        "acts": [],
    }
    today = pd.Timestamp.today().normalize()
    if (today - last).days > 5 or gap > max_gap:
        out["error"] = f"資料過期或有缺口(最大間隔 {gap} 天),今日不產生訊號"
        return out

    for n in mas:
        ma = c.rolling(n).mean()
        if len(c) < n + 3 or pd.isna(ma.iloc[-1]):
            out["rows"].append({"均線": f"MA{n}", "位置": "-", "距離": "-", "訊號": "資料不足"})
            continue
        above = c > ma
        state = scale2(c, v, n, aux_pos=0.75 if has_vol else 1.0)
        pos, prev = state.iloc[-1], state.iloc[-2]
        dist = (c.iloc[-1] / ma.iloc[-1] - 1) * 100
        up_t = above.iloc[-1] and not above.iloc[-2]
        up_y = above.iloc[-2] and not above.iloc[-3]
        dn_t = (not above.iloc[-1]) and c.iloc[-1] < c.iloc[-2]
        dn_y = (not above.iloc[-2]) and c.iloc[-2] < c.iloc[-3]
        tag = f"{t} MA{n}"
        if up_t and pos == 0.5:
            tip = "今日突破→先買50%,明天看續漲"
            out["acts"].append(("買進/加碼", f"{tag} 先買50%"))
        elif up_y and prev == 0.5:
            if pos > 0:
                tip = f"昨日突破,今日確認→持有{int(pos*100)}%"
                out["acts"].append(("買進/加碼", f"{tag} 加碼到{int(pos*100)}%"))
            else:
                tip = "昨日突破,今日假突破→出場"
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

text = st.text_area("觀察清單", DEFAULT_WATCH, height=140)

if st.button("開始掃描", type="primary"):
    watch = parse_watch(text)
    if not watch:
        st.warning("請輸入至少一檔股票")
        st.stop()

    results = []
    with st.spinner("抓資料中..."):
        for t, mas in watch.items():
            try:
                results.append(scan_one(t, mas))
            except Exception as e:
                results.append({"ticker": t, "error": f"執行失敗:{e}"})

    st.subheader("今日摘要")
    for k in ["買進/加碼", "賣出/出場", "觀察"]:
        items = [x for r in results for (kind, x) in r.get("acts", []) if kind == k]
        st.write(f"**{k}:** " + ("、".join(items) if items else "無"))
    st.caption("訊號僅供參考,隔天開盤價可能與收盤價不同。")

    st.subheader("各檔明細")
    for r in results:
        if "close" in r:
            note = "" if r["has_vol"] else "  [無成交量,量能略過]"
            st.markdown(f"**{r['ticker']}**  收盤 {r['close']:.2f} ({r['date']}){note}")
        else:
            st.markdown(f"**{r['ticker']}**")
        if "error" in r:
            st.warning(r["error"])
        if r.get("rows"):
            st.dataframe(pd.DataFrame(r["rows"]), hide_index=True, use_container_width=True)
