"""IDS-Shield — l'interface de démonstration.

Lancement :  streamlit run app.py
Le premier chargement prend ~40 s (entraînement du modèle et des défenses), ensuite c'est instantané.
"""
import json

import numpy as np
import streamlit as st

from src import config as C
from src.attaque import Pirate
from src.defense import FiltreVoisins, entrainement_adverse, proba_protegee
from src.donnees import preparer
from src.modele import entrainer, proba_attaque

st.set_page_config(page_title="IDS-Shield", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------
# Style : instrument de labo réseau (fond gris-bleu, encre marine,
# rouge = attaque détectée, ambre = laissée passer, sarcelle = bloquée)
# ---------------------------------------------------------------------------
PAPER, INK, MUTED, RULE = "#EEF1F4", "#14213D", "#5B6478", "#C9D1DC"
RED, AMBER, TEAL = "#C8323C", "#C98A00", "#0F7C7E"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,300..900&display=swap');
html, body, [class*="css"], .stApp, button, input, select, textarea {{
  font-family: 'Archivo', system-ui, sans-serif !important; color: {INK};
}}
.stApp {{ background: {PAPER}; }}
#MainMenu, header[data-testid="stHeader"], footer, [data-testid="stToolbar"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }}

.masthead {{ display:flex; align-items:flex-end; justify-content:space-between;
  border-bottom: 2px solid {INK}; padding-bottom: .9rem; margin-bottom: 1.4rem; gap: 2rem; flex-wrap: wrap; }}
.masthead h1 {{ font-stretch: 125%; font-weight: 850; font-size: 2.6rem; letter-spacing: -.02em;
  line-height: .95; margin: 0; padding: 0; color: {INK}; }}
.masthead p {{ margin: 0; color: {MUTED}; font-size: .98rem; max-width: 34rem; line-height: 1.45; }}

.verdict {{ background: #fff; border-left: 10px solid var(--c); padding: 1.3rem 1.6rem 1.1rem; margin: .2rem 0 1.6rem; }}
.verdict .word {{ font-stretch: 125%; font-weight: 850; font-size: 2.9rem; line-height: 1; color: var(--c);
  letter-spacing: -.02em; margin: 0 0 .35rem; }}
.verdict .why {{ color: {MUTED}; font-size: 1rem; margin: 0 0 1.1rem; }}

.bar {{ position: relative; height: 74px; margin-top: .4rem; }}
.bar .track {{ position:absolute; top: 30px; left:0; right:0; height: 14px; display:flex; }}
.bar .track .n {{ flex: 1; background: {TEAL}22; }}
.bar .track .a {{ flex: 1; background: {RED}22; }}
.bar .thr {{ position:absolute; left:50%; top: 18px; height: 38px; border-left: 2px dashed {INK}; }}
.bar .thrlab {{ position:absolute; left:50%; top: 0; transform: translateX(-50%); font-size:.78rem; color:{INK}; font-weight:600; }}
.bar .zl, .bar .zr {{ position:absolute; top: 0; font-size:.8rem; color:{MUTED}; }}
.bar .zl {{ left: 0; }} .bar .zr {{ right: 0; }}
.bar .mk {{ position:absolute; top: 25px; width: 24px; height: 24px; border-radius: 50%;
  transform: translateX(-50%); border: 3px solid #fff; box-shadow: 0 0 0 2px var(--c); background: var(--c);
  transition: left .7s cubic-bezier(.2,.8,.2,1); }}
.bar .mklab {{ position:absolute; top: 56px; transform: translateX(-50%); font-size:.8rem; font-weight:650;
  color: var(--c); white-space: nowrap; }}
.bar .ghost {{ opacity: .35; }}

.step {{ display:grid; grid-template-columns: 2.6rem 1fr; gap: .2rem .6rem; margin-bottom: .6rem; }}
.step .num {{ font-stretch: 125%; font-weight: 850; font-size: 2.1rem; line-height: 1; color: {INK}; }}
.step .num.off {{ color: {RULE}; }}
.step h3 {{ font-size: 1.12rem; font-weight: 750; margin: .15rem 0 .1rem; padding: 0; color: {INK}; }}
.step p {{ margin: 0; color: {MUTED}; font-size: .9rem; line-height: 1.4; }}

.conn {{ font-stretch: 75%; font-size: 1.05rem; line-height: 1.55; margin: .4rem 0 .2rem; }}
.conn b {{ font-weight: 700; }}

table.diff {{ width: 100%; border-collapse: collapse; font-stretch: 80%; font-size: .98rem; background: #fff; }}
table.diff th {{ text-align: left; font-weight: 650; color: {MUTED}; padding: .55rem .9rem; border-bottom: 2px solid {INK}; }}
table.diff td {{ padding: .42rem .9rem; border-bottom: 1px solid {RULE}; }}
table.diff td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.diff td.up {{ color: {AMBER}; font-weight: 700; }}
table.diff tr.fixed td {{ color: {MUTED}; }}

.note {{ color: {MUTED}; font-size: .88rem; margin-top: .5rem; }}

/* widgets */
.stButton > button {{ border-radius: 2px; border: 2px solid {INK}; background: {INK}; color: #fff;
  font-weight: 650; padding: .45rem 1.1rem; }}
.stButton > button:hover {{ background: #fff; color: {INK}; border-color: {INK}; }}
.stButton > button:focus-visible {{ outline: 3px solid {AMBER}; outline-offset: 2px; }}
div[data-baseweb="select"] > div {{ border-radius: 2px; background: #fff; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 650; font-size: 1rem; padding: .4rem 0; }}
.stTabs [aria-selected="true"] {{ color: {INK}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {INK}; height: 3px; }}

table.scen {{ width:100%; border-collapse: collapse; background:#fff; font-size: .98rem; }}
table.scen th {{ text-align:left; color:{MUTED}; font-weight:650; padding:.6rem .9rem; border-bottom:2px solid {INK}; }}
table.scen td {{ padding:.55rem .9rem; border-bottom:1px solid {RULE}; font-variant-numeric: tabular-nums; }}
table.scen td.hbcell {{ width: 34%; }}
table.diff th, table.diff td, table.scen th, table.scen td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
table.diff, table.scen {{ border: none !important; }}
.hb {{ position:relative; height: 12px; background: {PAPER}; }}
.hb span {{ position:absolute; left:0; top:0; bottom:0; background: var(--c); }}
@media (prefers-reduced-motion: reduce) {{ .bar .mk {{ transition: none; }} }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Le système (entraîné une seule fois, puis gardé en mémoire)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def charger_systeme():
    D = preparer()
    rf = entrainer(D["X_train"], D["y_train"])
    filtre = FiltreVoisins().apprendre(D["X_train"], D["y_train"])
    rf_durci = entrainement_adverse(rf, D["X_train"], D["y_train"], Pirate(D["enc"]))
    # Une connexion à la fois : pas besoin de calcul en parallèle
    rf.set_params(n_jobs=1)
    rf_durci.set_params(n_jobs=1)
    filtre.voisins.set_params(n_jobs=1)
    detectees = np.where((D["y_test"] == 1) & (rf.predict(D["X_test"]) == 1))[0]
    return D, rf, rf_durci, filtre, detectees


ss = st.session_state

st.markdown("""
<div class="masthead">
  <h1>IDS-Shield</h1>
  <p>Un détecteur d'intrusions par Random Forest, entraîné sur NSL-KDD.
  On prend une vraie attaque, on la déguise, puis on regarde si la défense la rattrape.</p>
</div>""", unsafe_allow_html=True)

if "systeme" not in ss:
    with st.spinner("Entraînement du détecteur et des défenses (≈ 40 s, une seule fois)…"):
        ss.systeme = charger_systeme()
D, rf, rf_durci, filtre, detectees = ss.systeme
enc = D["enc"]


def fr(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def p_attaque(modele, x):
    return float(proba_attaque(modele, x)[0])


def barre(marqueurs):
    """marqueurs : liste de (proba, libellé, couleur, fantôme?)."""
    h = ['<div class="bar"><div class="thrlab">seuil 0,5</div><div class="track"><div class="n"></div>'
         '<div class="a"></div></div><div class="thr"></div>'
         '<div class="zl">classé normal</div><div class="zr">classé attaque</div>']
    for p, lab, c, fantome in marqueurs:
        left = min(max(p, 0.015), 0.985) * 100
        h.append(f'<div class="mk{" ghost" if fantome else ""}" style="left:{left:.1f}%;--c:{c}"></div>')
        if not fantome:
            decal = "-100%" if left > 80 else ("0" if left < 20 else "-50%")
            marge = "margin-left:12px;" if left < 20 else ("margin-left:-12px;" if left > 80 else "")
            h.append(f'<div class="mklab" style="left:{left:.1f}%;transform:translateX({decal});{marge}--c:{c}">'
                     f'{lab} : {fr(p, 2)}</div>')
    h.append("</div>")
    return "".join(h)


def verdict(mot, pourquoi, couleur, marqueurs):
    return (f'<div class="verdict" style="--c:{couleur}"><div class="word">{mot}</div>'
            f'<p class="why">{pourquoi}</p>{barre(marqueurs)}</div>')


def valeur(nom, v):
    return fr(v, 2) if nom in C.TAUX else f"{int(round(v)):,}".replace(",", " ")


onglet_demo, onglet_res = st.tabs(["Démonstration", "Résultats de l'audit"])

# ===========================================================================
with onglet_demo:
    labels = D["test"]["label"].iloc[detectees].value_counts()
    types = [t for t in labels.index if labels[t] >= 5]
    if "idx" not in ss:
        ss.idx, ss.deg, ss.graine = int(detectees[0]), None, 0

    zone_verdict = st.empty()
    c1, c2, c3 = st.columns(3, gap="large")

    # --- 1. Choisir une attaque ---------------------------------------------
    with c1:
        st.markdown('<div class="step"><div class="num">1</div><div><h3>Choisir une attaque réelle</h3>'
                    '<p>Une connexion malveillante du jeu de test, que le modèle détecte.</p></div></div>',
                    unsafe_allow_html=True)
        type_choisi = st.selectbox("Type d'attaque", types, format_func=lambda t: f"{t}  ({labels[t]} exemples)")
        if st.button("Tirer une connexion", use_container_width=True) or \
                D["test"]["label"].iloc[ss.idx] != type_choisi:
            choix = detectees[D["test"]["label"].iloc[detectees].values == type_choisi]
            ss.graine += 1
            ss.idx = int(np.random.default_rng(ss.graine).choice(choix))
            ss.deg = None
        ligne = D["test"].iloc[ss.idx]
        st.markdown(f'<div class="conn"><b>{ligne["protocol_type"]}</b> vers le service <b>{ligne["service"]}</b>, '
                    f'état TCP <b>{ligne["flag"]}</b><br>{int(ligne["src_bytes"])} octets envoyés, '
                    f'{int(ligne["count"])} connexions récentes vers la même machine</div>', unsafe_allow_html=True)
    x0 = D["X_test"][ss.idx:ss.idx + 1]

    # --- 2. Déguiser --------------------------------------------------------
    with c2:
        st.markdown('<div class="step"><div class="num">2</div><div><h3>Déguiser l\'attaque</h3>'
                    '<p>Le pirate interroge le modèle et ajuste 22 variables de son trafic, '
                    'sans toucher au protocole ni au contenu.</p></div></div>', unsafe_allow_html=True)
        eps = st.slider("Modification maximale ε", 0.05, 0.30, C.EPSILON, 0.01,
                        help="De combien le pirate peut bouger chaque variable (échelle 0 à 1).")
        nb_req = st.slider("Requêtes autorisées", 50, 500, C.NB_REQUETES, 50)
        if st.button("Lancer l'attaque", use_container_width=True):
            with st.spinner("Le pirate interroge le modèle…"):
                ss.deg, req = Pirate(enc, eps).attaquer(lambda X: proba_attaque(rf, X), x0, nb_req, ss.graine)
            ss.req, ss.eps, ss.relance = int(req[0]), eps, False

    # --- 3. Défendre --------------------------------------------------------
    with c3:
        off = "" if ss.deg is not None else " off"
        st.markdown(f'<div class="step"><div class="num{off}">3</div><div><h3>Activer IDS-Shield</h3>'
                    '<p>Un filtre placé devant le modèle, et un modèle réentraîné '
                    'sur des attaques déguisées.</p></div></div>', unsafe_allow_html=True)
        avec_filtre = st.toggle("Filtre des voisins", value=False, disabled=ss.deg is None)
        avec_durci = st.toggle("Modèle durci (entraînement adverse)", value=False, disabled=ss.deg is None)
        if st.button("Relancer l'attaque contre cette défense", use_container_width=True,
                     disabled=ss.deg is None or not (avec_filtre or avec_durci)):
            modele = rf_durci if avec_durci else rf
            cible = (lambda X: proba_protegee(modele, filtre, X)) if avec_filtre else (lambda X: proba_attaque(modele, X))
            with st.spinner("Le pirate cherche à contourner la défense…"):
                ss.deg, req = Pirate(enc, ss.eps).attaquer(cible, x0, nb_req, ss.graine + 100)
            ss.req, ss.relance = int(req[0]), True

    # --- Verdict ------------------------------------------------------------
    p0 = p_attaque(rf, x0)
    if ss.deg is None:
        html = verdict("Attaque détectée", f"Connexion « {ligne['label']} » : le Random Forest donne "
                       f"{fr(p0, 2)} de probabilité d'attaque.", RED, [(p0, "connexion d'origine", RED, False)])
    else:
        xd = ss.deg
        modele = rf_durci if avec_durci else rf
        pd_ = p_attaque(modele, xd)
        decision = np.array([int(pd_ >= 0.5)])
        fantome = (p0, "", RED, True)
        note = " (attaque relancée contre la défense)" if ss.relance else ""
        if avec_filtre and filtre.bloque(xd, decision)[0]:
            part = filtre.part_attaques_voisins(xd)[0] * 100
            html = verdict("Bloquée par IDS-Shield", f"Le modèle la laissait passer, mais {part:.0f} % de ses "
                           f"10 voisins les plus proches sont des attaques.{note}", TEAL,
                           [fantome, (pd_, "après déguisement", AMBER, False)])
        elif decision[0] == 1 and ss.relance and np.allclose(xd, x0):
            html = verdict("Attaque détectée", f"Après {ss.req} requêtes, le pirate n'a trouvé aucune "
                           f"modification qui passe la défense.", RED, [(pd_, "connexion", RED, False)])
        elif decision[0] == 1:
            qui = "Le modèle durci la reconnaît" if avec_durci else "Le déguisement n'a pas suffi"
            html = verdict("Attaque détectée", f"{qui} : probabilité d'attaque {fr(pd_, 2)}.{note}", RED,
                           [fantome, (pd_, "après déguisement", RED, False)])
        else:
            html = verdict("Laissée passer", f"Après {ss.req} requêtes, la même attaque passe pour du trafic "
                           f"normal (ε = {fr(ss.eps, 2)}).{note}", AMBER,
                           [fantome, (pd_, "après déguisement", AMBER, False)])
    zone_verdict.markdown(html, unsafe_allow_html=True)

    # --- Ce qui a changé ----------------------------------------------------
    if ss.deg is not None:
        avant, apres = enc.en_vraies_valeurs(x0)[0], enc.en_vraies_valeurs(ss.deg)[0]
        lignes = [(n, a, b) for n, a, b in zip(C.NOMBRES, avant, apres) if abs(a - b) > 1e-6]
        st.markdown("#### Ce que le pirate a modifié")
        corps = "".join(f'<tr><td>{n}</td><td class="num">{valeur(n, a)}</td>'
                        f'<td class="num up">{valeur(n, b)}</td></tr>' for n, a, b in lignes)
        corps += (f'<tr class="fixed"><td>protocole, service, état TCP, contenu</td>'
                  f'<td class="num">{ligne["protocol_type"]} / {ligne["service"]} / {ligne["flag"]}</td>'
                  f'<td class="num">inchangés</td></tr>')
        st.markdown(f'<table class="diff"><tr><th>Variable</th><th style="text-align:right">Avant</th>'
                    f'<th style="text-align:right">Après</th></tr>{corps}</table>', unsafe_allow_html=True)
        st.markdown(f'<p class="note">{len(lignes)} variables modifiées sur 22 autorisées. Compteurs entiers, '
                    'taux arrondis au centième : le trafic reste réaliste.</p>', unsafe_allow_html=True)

# ===========================================================================
with onglet_res:
    fichier = C.DOSSIER_RESULTATS / "resultats.json"
    if not fichier.exists():
        st.info("Pas encore de résultats : lancez `python main.py`, puis rechargez la page.")
    else:
        R = json.loads(fichier.read_text(encoding="utf-8"))
        st.markdown(f"#### Cinq scénarios, ε = {fr(R['epsilon'], 2)}")
        st.markdown('<p class="note" style="margin-top:-.4rem">1 000 connexions normales et 1 000 attaques '
                    'du jeu de test. Dans les scénarios avec défense, le pirate relance son attaque, '
                    'sauf pour le filtre seul.</p>', unsafe_allow_html=True)
        corps = ""
        for nom, m in R["scenarios"].items():
            coul = RED if m["recall"] < 0.5 else TEAL
            corps += (f'<tr><td>{nom}</td><td class="hbcell"><div class="hb"><span style="width:{m["recall"]*100:.1f}%;'
                      f'--c:{coul}"></span></div></td><td>{fr(m["recall"]*100)} %</td>'
                      f'<td>{fr(m["fpr"]*100)} %</td><td>{fr(m["f1"], 3)}</td></tr>')
        st.markdown(f'<table class="scen"><tr><th>Scénario</th><th colspan="2">Attaques détectées</th>'
                    f'<th>Normales bloquées</th><th>F1</th></tr>{corps}</table>', unsafe_allow_html=True)
        t = R["temps_ms_1000"]
        st.markdown(f'<p class="note">Temps pour 1 000 connexions : {t["modele_seul"]:.0f} ms avec le modèle seul, '
                    f'{t["avec_filtre"]:.0f} ms avec le filtre.</p>', unsafe_allow_html=True)
        st.markdown("#### Figures")
        st.image(str(C.DOSSIER_RESULTATS / "1_scenarios.png"), use_container_width=True)
        g, d = st.columns(2, gap="large")
        g.image(str(C.DOSSIER_RESULTATS / "3_succes_selon_epsilon.png"), use_container_width=True)
        d.image(str(C.DOSSIER_RESULTATS / "2_matrices_confusion.png"), use_container_width=True)
