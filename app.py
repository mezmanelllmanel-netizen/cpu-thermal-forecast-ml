"""
Cockpit thermique temps reel - prevision proactive de la temperature CPU.
Lancement :  python -m streamlit run app.py
"""
import glob, os, textwrap, time
from datetime import timedelta
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from live_engine import Engine, LiveSource, ReplaySource

st.set_page_config(page_title="Prévision thermique CPU", page_icon="🌡️", layout="wide")
FAST = os.environ.get("APP_FAST") == "1"
MAX_TICKS = int(os.environ.get("APP_MAX_TICKS", "0"))

# ---------- palette : une echelle de chaleur (froid -> critique), utilisee comme donnee
INK, SURFACE, LINE = "#0F1220", "#171B2E", "#262B45"
TEXT, MUTED = "#E8EAF3", "#8D93B0"
ICE, AMBER, CRIT, OK = "#7CC6FF", "#FFB454", "#FF5468", "#43D9B4"
RISK = {"Normal": OK, "Modere": AMBER, "Critique": CRIT}
RISK_LABEL = {"Normal": "Normal", "Modere": "Modéré", "Critique": "Critique"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Instrument Sans', system-ui, sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 15% -10%, #1B2040 0%, #0F1220 60%); color: #E8EAF3; }
.block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1400px; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #121527; border-right: 1px solid #262B45; }
h1, h2, h3 { font-family: 'Bricolage Grotesque', sans-serif; letter-spacing: -0.02em; }
.hdr { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; margin-bottom:18px; flex-wrap:wrap; }
.hdr h1 { margin:0; font-size:2.5rem; font-weight:700; line-height:1.05; }
.hdr p { margin:6px 0 0 0; color:#8D93B0; font-size:1.02rem; max-width:620px; }
.pills { display:flex; gap:8px; flex-wrap:wrap; }
.pill { border:1px solid #262B45; background:#171B2E; color:#C9CDE3; padding:6px 12px; border-radius:999px; font-size:.85rem; }
.pill b { color:#7CC6FF; font-weight:600; }
.banner { display:flex; align-items:center; gap:16px; padding:16px 20px; border-radius:14px; border:1px solid var(--c);
          background: linear-gradient(90deg, color-mix(in srgb, var(--c) 18%, #0F1220), #131729 70%); margin-bottom:18px; }
.banner .dot { width:14px; height:14px; border-radius:50%; background:var(--c); box-shadow:0 0 14px var(--c); flex:none; }
.banner.crit .dot { animation: pulse 1.3s ease-in-out infinite; }
.banner .t { font-family:'Bricolage Grotesque',sans-serif; font-size:1.35rem; font-weight:700; }
.banner .s { color:#B5BAD3; font-size:.98rem; margin-top:2px; }
@keyframes pulse { 0%,100% { transform:scale(1); opacity:1; } 50% { transform:scale(1.5); opacity:.55; } }
@media (prefers-reduced-motion: reduce) { .banner.crit .dot { animation:none; } }
.now { text-align:center; font-family:'Bricolage Grotesque',sans-serif; font-size:3.2rem; font-weight:700; line-height:1; margin-top:-34px; }
.gauge-note { text-align:center; margin-top:10px; color:#8D93B0; font-size:.95rem; }
.gauge-note b { color:#7CC6FF; font-family:'Bricolage Grotesque',sans-serif; font-size:1.7rem; font-weight:700; }
.strip { display:grid; grid-template-columns: repeat(5, 1fr); border-top:1px solid #262B45; border-bottom:1px solid #262B45;
         margin:18px 0 26px 0; }
.strip > div { padding:14px 18px; border-right:1px solid #262B45; }
.strip > div:last-child { border-right:none; }
.strip span { display:block; color:#8D93B0; font-size:.88rem; }
.strip b { font-family:'Bricolage Grotesque',sans-serif; font-size:1.75rem; font-weight:700; }
.sec { font-family:'Bricolage Grotesque',sans-serif; font-size:1.15rem; font-weight:700; margin:0 0 12px 0; }
.proc { display:grid; grid-template-columns: 1fr 64px; gap:4px 12px; align-items:center; margin-bottom:10px; }
.proc .n { font-size:.96rem; color:#E8EAF3; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.proc .v { text-align:right; color:#8D93B0; font-size:.92rem; }
.bar { grid-column:1 / span 2; height:5px; background:#1E2340; border-radius:3px; overflow:hidden; }
.bar i { display:block; height:100%; background:linear-gradient(90deg,#3E8E7E,#FFB454); border-radius:3px; }
.model-line { display:flex; justify-content:space-between; padding:9px 0; border-bottom:1px solid #1E2340; font-size:.96rem; }
.model-line span { color:#8D93B0; }
.gain { margin-top:14px; padding:12px 14px; border-left:3px solid #7CC6FF; background:#141830; color:#C9CDE3; font-size:.96rem; }
.loading { padding:30px 4px; }
.loading .t { font-family:'Bricolage Grotesque',sans-serif; font-size:1.3rem; font-weight:700; }
.loading .s { color:#8D93B0; margin:4px 0 14px 0; }
.track { height:6px; background:#1E2340; border-radius:3px; overflow:hidden; max-width:520px; }
.track i { display:block; height:100%; background:linear-gradient(90deg,#7CC6FF,#FFB454); }
</style>
"""


def html(s):
    return textwrap.dedent(s).strip().replace("\n", "")


def show(fig, key):
    try:
        st.plotly_chart(fig, key=key, width="stretch", config={"displayModeBar": False})
    except TypeError:
        st.plotly_chart(fig, key=key, use_container_width=True, config={"displayModeBar": False})


def gauge(temp, pred):
    fig = go.Figure(go.Indicator(
        mode="gauge", value=temp,
        gauge={"axis": {"range": [30, 105], "tickcolor": MUTED, "tickfont": {"color": MUTED, "size": 11}},
               "bar": {"color": "rgba(255,255,255,0.92)", "thickness": 0.16},
               "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
               "steps": [{"range": [30, 55], "color": "#2A5B78"}, {"range": [55, 70], "color": "#2F7F74"},
                         {"range": [70, 85], "color": "#B98228"}, {"range": [85, 95], "color": "#C7552A"},
                         {"range": [95, 105], "color": "#B02D40"}],
               "threshold": {"line": {"color": ICE, "width": 5}, "thickness": 0.92, "value": min(max(pred, 30), 105)}}))
    fig.update_layout(height=230, margin=dict(l=24, r=24, t=16, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font={"color": TEXT})
    return fig


def trend_chart(eng):
    h = pd.DataFrame(eng.hist[-300:])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=h["ts"], y=h["cpu"], name="Charge CPU", fill="tozeroy", line=dict(width=0),
                             fillcolor="rgba(141,147,176,0.13)", hovertemplate="%{y:.0f} %"), secondary_y=True)
    fig.add_trace(go.Scatter(x=h["ts"], y=h["temp"], line=dict(color="rgba(255,138,76,0.25)", width=9),
                             hoverinfo="skip", showlegend=False), secondary_y=False)
    fig.add_trace(go.Scatter(x=h["ts"], y=h["temp"], name="Mesurée", line=dict(color="#FF9A5C", width=2.6),
                             hovertemplate="%{y:.1f} °C"), secondary_y=False)
    fig.add_trace(go.Scatter(x=h["ts"] + timedelta(seconds=eng.H), y=h["pred"], name=f"Prévue (annoncée {eng.H} s avant)",
                             line=dict(color=ICE, width=2.2, dash="dot"), hovertemplate="%{y:.1f} °C"), secondary_y=False)
    now = h["ts"].iloc[-1]
    fig.add_vrect(x0=now, x1=now + timedelta(seconds=eng.H), fillcolor="rgba(124,198,255,0.08)", line_width=0)
    fig.add_shape(type="line", x0=now, x1=now, y0=0, y1=1, yref="paper", line=dict(color=MUTED, width=1, dash="dash"))
    fig.add_annotation(x=now, y=1.04, yref="paper", text="maintenant", showarrow=False,
                       font=dict(color=MUTED, size=12))
    fig.update_yaxes(title_text="°C", gridcolor="#1E2340", zeroline=False, secondary_y=False)
    fig.update_yaxes(range=[0, 100], showgrid=False, showticklabels=False, secondary_y=True)
    fig.update_xaxes(gridcolor="#1E2340", zeroline=False)
    fig.update_layout(height=330, margin=dict(l=8, r=8, t=26, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15, font=dict(color="#C9CDE3")))
    return fig


# ---------- theme sombre : installe automatiquement la configuration Streamlit si absente
CFG = ".streamlit/config.toml"
if not os.path.exists(CFG):
    os.makedirs(".streamlit", exist_ok=True)
    open(CFG, "w", encoding="utf-8").write(
        '[theme]\nbase = "dark"\nprimaryColor = "#7CC6FF"\nbackgroundColor = "#0F1220"\n'
        'secondaryBackgroundColor = "#171B2E"\ntextColor = "#E8EAF3"\n\n'
        '[client]\ntoolbarMode = "minimal"\n\n[browser]\ngatherUsageStats = false\n')
    st.warning("Thème sombre installé : arrêtez l'application (Ctrl+C) et relancez-la pour l'activer.")
st.markdown(CSS, unsafe_allow_html=True)

horizons = sorted(int(os.path.basename(p).split("_H")[1].split(".")[0])
                  for p in glob.glob("models/best_offline_H*.joblib")) or [10]
with st.sidebar:
    st.markdown("### Réglages")
    src_name = st.radio("Source des données", ["Direct (capteurs)", "Rejeu d'un enregistrement"])
    logs = sorted(glob.glob("data/log_*.csv") + glob.glob("sample_data/log_*.csv"))
    replay = st.selectbox("Enregistrement", logs) if src_name.startswith("Rejeu") and logs else None
    mode_label = st.radio("Modèle actif", ["B · Continu (apprend en direct)", "A · Hors-ligne (figé)"])
    H = st.selectbox("Horizon de prévision (secondes)", horizons)
    st.caption("Avec le modèle B, chaque prévision est comparée à la température réellement observée "
               "quelques secondes plus tard, et le modèle s'en sert pour s'améliorer.")
mode = "B" if mode_label.startswith("B") else "A"

key = (src_name, replay, mode, H)
if st.session_state.get("key") != key:
    try:
        source = ReplaySource(replay) if replay else LiveSource()
        st.session_state.engine = Engine(source, mode=mode, H=H)
        st.session_state.key = key
    except Exception as e:
        st.error(f"Impossible de démarrer : {e}")
        st.stop()
eng = st.session_state.engine

st.markdown(html(f"""
<div class="hdr"><div><h1>Prévision thermique du processeur</h1>
<p>Le modèle annonce la température {eng.H} secondes avant qu'elle n'arrive, pour réagir avant la surchauffe.</p></div>
<div class="pills"><span class="pill">Source <b>{eng.source.name}</b></span>
<span class="pill">Approche <b>{'B · continue' if eng.mode == 'B' else 'A · hors-ligne'}</b></span>
<span class="pill">Horizon <b>{eng.H} s</b></span></div></div>"""), unsafe_allow_html=True)

ph_alert = st.empty()
col_g, col_c = st.columns([1, 2.2], gap="large")
ph_gauge, ph_chart = col_g.empty(), col_c.empty()
ph_strip = st.empty()
col_p, col_m = st.columns([1, 1], gap="large")
ph_proc, ph_model = col_p.empty(), col_m.empty()

tick = 0
while True:
    t_start = time.time()
    s = eng.step()
    tick += 1
    if s["error"]:
        ph_alert.error(s["error"])
    elif not s["ready"]:
        pct = int(s["warmup"] * 100)
        ph_alert.markdown(html(f"""<div class="loading"><div class="t">Le modèle observe votre ordinateur…</div>
        <div class="s">Il lui faut environ une minute d'historique avant sa première prévision.</div>
        <div class="track"><i style="width:{pct}%"></i></div></div>"""), unsafe_allow_html=True)
    else:
        stt, name = eng.stats(), s["risk_name"]
        c = RISK[name]
        msgs = {"Critique": ("Hausse thermique importante annoncée",
                             f"Environ {s['pred']:.0f} °C dans {eng.H} s ({s['delta']:+.1f} °C). Réduisez la charge si possible."),
                "Modere": ("Vigilance : la température monte",
                           f"Environ {s['pred']:.0f} °C dans {eng.H} s ({s['delta']:+.1f} °C)."),
                "Normal": ("Situation thermique normale",
                           f"Environ {s['pred']:.0f} °C dans {eng.H} s ({s['delta']:+.1f} °C).")}[name]
        ph_alert.markdown(html(f"""<div class="banner {'crit' if name == 'Critique' else ''}" style="--c:{c}">
        <div class="dot"></div><div><div class="t">{msgs[0]}</div><div class="s">{msgs[1]}</div></div></div>"""),
                          unsafe_allow_html=True)

        with ph_gauge.container():
            show(gauge(s["temp"], s["pred"]), f"g_{tick}")
            st.markdown(html(f"""<div class="now">{s['temp']:.0f} °C</div><div class="gauge-note">Dans {eng.H} s, le modèle prévoit<br>
            <b>{s['pred']:.1f} °C</b> &nbsp;<span style="color:{c}">· risque {RISK_LABEL[name].lower()}</span></div>"""),
                        unsafe_allow_html=True)
        with ph_chart.container():
            show(trend_chart(eng), f"c_{tick}")

        ph_strip.markdown(html(f"""<div class="strip">
        <div><span>Température actuelle</span><b>{s['temp']:.0f} °C</b></div>
        <div><span>Variation prévue</span><b>{s['delta']:+.1f} °C</b></div>
        <div><span>Charge CPU</span><b>{s['cpu']:.0f} %</b></div>
        <div><span>Mémoire utilisée</span><b>{s['ram']:.0f} %</b></div>
        <div><span>Temps de calcul</span><b>{stt['infer_ms']:.1f} ms</b></div></div>"""), unsafe_allow_html=True)

        procs = "".join(html(f"""<div class="proc"><div class="n">{n_ or '—'}</div><div class="v">{c_:.1f} %</div>
            <div class="bar"><i style="width:{min(100.0, c_ * 1.6):.0f}%"></i></div></div>""") for n_, c_ in s["tops"])
        ph_proc.markdown(f'<div class="sec">Processus les plus actifs</div>{procs}', unsafe_allow_html=True)

        m, nv = stt["mae_model"], stt["mae_naive"]
        gain = ""
        if m is not None and nv:
            g = (1 - m / nv) * 100
            gain = (f'<div class="gain">Sur les 2 dernières minutes, l\'erreur moyenne est de <b>{m:.2f} °C</b> '
                    f'avec le modèle, contre <b>{nv:.2f} °C</b> si l\'on supposait « aucun changement » '
                    f'({g:+.0f} %).</div>')
        upd = f"{stt['n_updates']} prévisions apprises" if eng.mode == "B" else "modèle figé"
        warn = (f'<div class="gain" style="border-color:{AMBER}">{stt["missing"]} variable(s) attendue(s) '
                f'par le modèle ne sont pas disponibles en direct.</div>') if stt["missing"] else ""
        ph_model.markdown(html(f"""<div class="sec">Transparence du modèle</div>
        <div class="model-line"><span>Modèle actif</span><b>{eng.model_name}</b></div>
        <div class="model-line"><span>Mise à jour</span><b>{upd}</b></div>
        <div class="model-line"><span>Seuils de risque</span><b>modéré ≥ {s['thr'][0]:.0f} °C · critique ≥ {s['thr'][1]:.0f} °C</b></div>
        {gain}{warn}"""), unsafe_allow_html=True)

    if MAX_TICKS and tick >= MAX_TICKS:
        break
    if not FAST:
        time.sleep(max(0.0, 1.0 - (time.time() - t_start)))
