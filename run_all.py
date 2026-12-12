"""IDS-Shield — Pipeline complet de l'audit (Phases 1 à 4).

Usage :
    python run_all.py            # exécution complète (~4-6 min sur CPU)
    python run_all.py --quick    # version rapide (~1-2 min) pour tester

Produit dans results/ : metrics.json, RESULTATS.md, exemple_evasion.csv
et les figures dans results/figures/.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src import config as C
from src import attacks as A
from src import data as Dm
from src import defenses as Df
from src import evaluation as E
from src import models as M


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(quick=False):
    t_start = time.time()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    n_att = 300 if quick else C.N_ATTACK_SAMPLES
    n_cln = 300 if quick else C.N_CLEAN_SAMPLES
    queries = 150 if quick else C.BLACKBOX_QUERIES
    eps_grid = [0.05, 0.15, 0.30] if quick else C.EPS_GRID
    R = {"config": {"epsilon": C.EPSILON, "n_attaques": n_att, "n_normaux": n_cln,
                    "requetes_boite_noire": queries, "quick": quick}}

    # ===================== PHASE 1 : données + modèles =====================
    log("Phase 1 — Chargement et prétraitement de NSL-KDD")
    D = Dm.prepare()
    pre = D["pre"]
    R["donnees"] = {
        "n_total": len(D["df"]), "n_train": len(D["train"]), "n_val": len(D["val"]),
        "n_test": len(D["test"]), "n_features": D["X_train"].shape[1],
        "part_attaques": float(D["df"]["y"].mean()),
        "n_features_controlables": int(pre.controllable_mask().sum()),
    }
    log(f"  {R['donnees']}")

    log("Entraînement Random Forest (cible de production) et MLP (substitut / boîte blanche)")
    rf = M.train_random_forest(D["X_train"], D["y_train"])
    mlp = M.train_mlp(D["X_train"], D["y_train"])
    R["baseline"] = {
        "random_forest": E.classif_metrics(D["y_test"], rf.predict(D["X_test"])),
        "mlp": E.classif_metrics(D["y_test"], mlp.predict(D["X_test"])),
    }
    log(f"  RF  F1={R['baseline']['random_forest']['f1']:.4f} | MLP F1={R['baseline']['mlp']['f1']:.4f}")

    # Échantillon d'évaluation : attaques + trafic légitime du jeu de test
    att_idx = rng.choice(np.where(D["y_test"] == 1)[0], n_att, replace=False)
    nor_idx = rng.choice(np.where(D["y_test"] == 0)[0], n_cln, replace=False)
    X0, Xn = D["X_test"][att_idx], D["X_test"][nor_idx]
    y_eval = np.r_[np.zeros(n_cln, int), np.ones(n_att, int)]

    # ===================== PHASE 2 : attaques =====================
    log(f"Phase 2 — Attaques par évasion (ε = {C.EPSILON})")
    tm = A.ThreatModel(pre, C.EPSILON)
    X_fgsm = A.fgsm(mlp, X0, tm)
    X_pgd = A.pgd(mlp, X0, tm)
    t = time.time()
    X_bb, q = A.random_search(M.AttackClassProba(rf), X0, tm, queries)
    t_bb = time.time() - t
    R["attaques"] = [
        A.attack_report(mlp, X0, X_fgsm, "FGSM — boîte blanche sur MLP"),
        A.attack_report(mlp, X0, X_pgd, "PGD — boîte blanche sur MLP"),
        A.attack_report(rf, X0, X_pgd, "Transfert PGD (MLP substitut) -> RF"),
        A.attack_report(rf, X0, X_bb, "Random Search — boîte noire sur RF"),
    ]
    R["attaques"][-1]["requetes_moyennes"] = float(q.mean())
    R["attaques"][-1]["duree_s"] = t_bb
    for r in R["attaques"]:
        log(f"  {r['attaque']:<40} ASR={r['ASR']*100:5.1f} %  L2={r['L2_moyen']:.3f}")

    succ = (rf.predict(X0) == 1) & (rf.predict(X_bb) == 0)
    X_succ = X_bb[succ]

    # Analyse des vulnérabilités : quelles variables bougent ?
    delta = np.abs(X_bb[succ] - X0[succ])
    num = pre.n_num
    names = pre.feature_names[:num]
    E.plot_feature_sensitivity(names, delta[:, :num].mean(0), (delta[:, :num] > 1e-9).mean(0),
                               C.FIG_DIR / "02_variables_sensibles.png")
    imp = pd.Series(rf.feature_importances_, index=pre.feature_names).sort_values(ascending=False)
    R["top_importances_rf"] = imp.head(10).round(4).to_dict()
    E.plot_pca(Xn, X0[succ], X_succ, C.FIG_DIR / "03_acp_frontiere.png")

    # Exemple concret en unités physiques
    if succ.any():
        i = int(np.argmax(succ))
        raw0 = pre.inverse_numeric(X0[i:i + 1])[0]
        rawa = pre.inverse_numeric(X_bb[i:i + 1])[0]
        ex = pd.DataFrame({"variable": names, "avant": raw0.round(2), "apres": rawa.round(2)})
        ex = ex[np.abs(ex["avant"] - ex["apres"]) > 1e-6]
        ex.to_csv(C.RESULTS_DIR / "exemple_evasion.csv", index=False)
        R["exemple_evasion"] = {
            "label_reel": str(D["test"].iloc[att_idx[i]]["label"]),
            "p_attaque_avant": float(rf.predict_proba(X0[i:i + 1])[0, 1]),
            "p_attaque_apres": float(rf.predict_proba(X_bb[i:i + 1])[0, 1]),
            "modifications": ex.to_dict(orient="records"),
        }

    # ===================== PHASE 3 : défenses =====================
    log("Phase 3 — Contre-mesures")
    X_val_legit = D["X_val"][D["y_val"] == 0]
    lof = Df.AnomalyGuard("lof").fit(D["X_train"], X_val_legit)
    iso = Df.AnomalyGuard("iforest").fit(D["X_train"], X_val_legit)
    knn = Df.ConsistencyGuard(k=10).fit(D["X_train"], D["y_train"])
    E.plot_guard_roc({
        "LOF": (lof.score(Xn), lof.score(X_succ), E.BLUE),
        "Isolation Forest": (iso.score(Xn), iso.score(X_succ), E.ORANGE),
        "Vote kNN (cohérence)": (knn.attack_vote(Xn), knn.attack_vote(X_succ), E.AQUA),
    }, C.FIG_DIR / "04_roc_detecteurs.png")

    yn_rf = rf.predict(Xn)
    ya_rf = rf.predict(X_succ)
    base_ms = Df.latency_ms(rf.predict, Xn)
    R["gardes"] = {}
    for name, g in [("Isolation Forest", iso), ("LOF", lof), ("Cohérence kNN", knn)]:
        R["gardes"][name] = {
            "TPR_sur_evasions": float(g.flags(X_succ, ya_rf).mean()) if len(X_succ) else None,
            "FPR_trafic_legitime": float(g.flags(Xn, yn_rf).mean()),
            "latence_ms_pour_1000": Df.latency_ms(lambda X: g.flags(X, rf.predict(X)), Xn)
            * 1000 / len(Xn),
        }
    ids = Df.DefendedIDS(rf, {"LOF": lof, "kNN": knn})
    R["gardes"]["Garde combinée (LOF + kNN)"] = {
        "TPR_sur_evasions": float(ids.predict(X_succ).mean()) if len(X_succ) else None,
        "FPR_trafic_legitime": float(ids.predict(Xn).mean()),
        "latence_ms_pour_1000": Df.latency_ms(ids.predict, Xn) * 1000 / len(Xn),
    }
    R["latence_rf_seul_ms_pour_1000"] = base_ms * 1000 / len(Xn)
    for k, v in R["gardes"].items():
        log(f"  {k:<28} TPR={v['TPR_sur_evasions']:.3f} FPR={v['FPR_trafic_legitime']:.3f}")

    log("Entraînement adverse du Random Forest")
    rf_at, at_info = Df.adversarial_training(rf, D["X_train"], D["y_train"], tm,
                                             n_adv=1500 if quick else 4000,
                                             queries=100 if quick else 150)
    R["entrainement_adverse"] = {**at_info, "clean": E.classif_metrics(D["y_test"], rf_at.predict(D["X_test"]))}
    X_bb_at, _ = A.random_search(M.AttackClassProba(rf_at), X0, tm, queries, seed=7)
    R["entrainement_adverse"]["attaque_adaptative"] = A.attack_report(
        rf_at, X0, X_bb_at, "Random Search adaptative sur RF durci")
    log(f"  RF durci : ASR adaptative = {R['entrainement_adverse']['attaque_adaptative']['ASR']*100:.1f} %")

    log("Attaque adaptative contre la défense complète (RF durci + gardes)")
    ids_full = Df.DefendedIDS(rf_at, {"LOF": lof, "kNN": knn})
    n_full = min(300, n_att) if not quick else 150
    X0f = X0[:n_full]
    X_full, _ = A.random_search(M.AttackClassProba(ids_full), X0f, tm,
                                150 if not quick else 80, seed=11)

    # ===================== PHASE 4 : comparaison =====================
    log("Phase 4 — Évaluation comparative")
    X_mix_clean = np.vstack([Xn, X0])
    X_mix_adv = np.vstack([Xn, X_bb])
    X_mix_at = np.vstack([Xn, X_bb_at])
    scen = {
        "1. Référence (données saines)": (rf.predict(X_mix_clean), y_eval),
        "2. Sous attaque, sans défense": (rf.predict(X_mix_adv), y_eval),
        "3. Sous attaque + garde LOF/kNN": (ids.predict(X_mix_adv), y_eval),
        "4. Attaque adaptative + RF durci": (rf_at.predict(X_mix_at), y_eval),
    }
    R["scenarios"] = {k: E.classif_metrics(yt, yp) for k, (yp, yt) in scen.items()}
    y_full = np.r_[ids_full.predict(Xn), ids_full.predict(X_full)]
    yt_full = np.r_[np.zeros(len(Xn), int), np.ones(n_full, int)]
    R["scenarios"]["5. Attaque adaptative + défense complète"] = E.classif_metrics(yt_full, y_full)
    R["scenarios"]["5. Attaque adaptative + défense complète"]["note"] = f"{n_full} attaques adaptatives"

    E.plot_confusions([("Référence", y_eval, scen["1. Référence (données saines)"][0]),
                       ("Sous attaque", y_eval, scen["2. Sous attaque, sans défense"][0]),
                       ("Sous attaque + garde", y_eval, scen["3. Sous attaque + garde LOF/kNN"][0])],
                      C.FIG_DIR / "05_matrices_confusion.png")
    E.plot_scenarios([(k.split(". ")[1].replace(" + ", "\n+ ").replace(", ", ",\n"),
                       v["recall"], v["fpr"]) for k, v in R["scenarios"].items()],
                     C.FIG_DIR / "06_scenarios.png")

    log("Courbes ASR en fonction de ε")
    curves = {"PGD boîte blanche (MLP)": [], "Transfert MLP -> RF": [],
              "Boîte noire sur RF": [], "Boîte noire sur RF, après garde": [],
              "Boîte noire adaptative sur RF durci": []}
    for eps in eps_grid:
        tme = A.ThreatModel(pre, eps)
        Xp = A.pgd(mlp, X0, tme)
        curves["PGD boîte blanche (MLP)"].append(A.attack_report(mlp, X0, Xp)["ASR"])
        curves["Transfert MLP -> RF"].append(A.attack_report(rf, X0, Xp)["ASR"])
        Xb, _ = A.random_search(M.AttackClassProba(rf), X0, tme, queries)
        s = (rf.predict(X0) == 1) & (rf.predict(Xb) == 0)
        curves["Boîte noire sur RF"].append(s.sum() / max((rf.predict(X0) == 1).sum(), 1))
        passed = s & (ids.predict(Xb) == 0)
        curves["Boîte noire sur RF, après garde"].append(passed.sum() / max((rf.predict(X0) == 1).sum(), 1))
        Xb2, _ = A.random_search(M.AttackClassProba(rf_at), X0, tme, queries, seed=7)
        curves["Boîte noire adaptative sur RF durci"].append(A.attack_report(rf_at, X0, Xb2)["ASR"])
        log(f"  ε={eps:.2f} " + " | ".join(f"{v[-1]*100:.0f}%" for v in curves.values()))
    R["courbes_epsilon"] = {"epsilon": eps_grid, **{k: [float(x) for x in v] for k, v in curves.items()}}
    E.plot_eps_curves(eps_grid, {
        "PGD boîte blanche (MLP)": (curves["PGD boîte blanche (MLP)"], E.VIOLET, "-"),
        "Transfert MLP -> RF": (curves["Transfert MLP -> RF"], E.YELLOW, "-"),
        "Boîte noire sur RF": (curves["Boîte noire sur RF"], E.ORANGE, "-"),
        "Boîte noire sur RF, après garde": (curves["Boîte noire sur RF, après garde"], E.BLUE, "--"),
        "Boîte noire adaptative sur RF durci": (curves["Boîte noire adaptative sur RF durci"], E.AQUA, "--"),
    }, C.FIG_DIR / "01_asr_vs_epsilon.png", "Robustesse du modèle selon le budget de l'attaquant")

    R["duree_totale_s"] = time.time() - t_start
    with open(C.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2, default=float)
    write_markdown(R)
    log(f"Terminé en {R['duree_totale_s']:.0f} s — voir results/RESULTATS.md")


def pct(x):
    return "—" if x is None else f"{x*100:.1f} %"


def write_markdown(R):
    L = ["# Résultats de l'audit IDS-Shield", "",
         f"_Généré automatiquement par `run_all.py` — ε = {R['config']['epsilon']}, "
         f"{R['config']['n_attaques']} attaques et {R['config']['n_normaux']} connexions normales évaluées._", "",
         "## 1. Modèles de référence (jeu de test sain)", "",
         "| Modèle | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for k, v in R["baseline"].items():
        L.append(f"| {k} | {v['accuracy']:.4f} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} |")
    L += ["", "## 2. Attaques par évasion", "",
          "| Attaque | ASR | L2 moyen | L∞ moyen | Variables modifiées |", "|---|---|---|---|---|"]
    for r in R["attaques"]:
        L.append(f"| {r['attaque']} | **{pct(r['ASR'])}** | {r['L2_moyen']:.3f} | {r['Linf_moyen']:.3f} | {r['n_features_modifiees']:.1f} |")
    ex = R.get("exemple_evasion")
    if ex:
        L += ["", f"**Exemple concret** (attaque réelle `{ex['label_reel']}`) : P(attaque) passe de "
              f"{ex['p_attaque_avant']:.2f} à {ex['p_attaque_apres']:.2f}.", "",
              "| Variable | Avant | Après |", "|---|---|---|"]
        L += [f"| {m['variable']} | {m['avant']} | {m['apres']} |" for m in ex["modifications"]]
    L += ["", "## 3. Contre-mesures (filtres en entrée)", "",
          "| Garde | Évasions bloquées (TPR) | Trafic légitime bloqué (FPR) | Latence / 1000 req. |",
          "|---|---|---|---|"]
    for k, v in R["gardes"].items():
        L.append(f"| {k} | {pct(v['TPR_sur_evasions'])} | {pct(v['FPR_trafic_legitime'])} | {v['latence_ms_pour_1000']:.0f} ms |")
    L.append(f"\nLatence du RF seul : {R['latence_rf_seul_ms_pour_1000']:.0f} ms / 1000 requêtes.")
    at = R["entrainement_adverse"]
    L += ["", "## 4. Entraînement adverse", "",
          f"- {at['n_exemples_adverses']} exemples adverses ajoutés à l'entraînement",
          f"- F1 sur données saines après durcissement : {at['clean']['f1']:.4f}",
          f"- ASR d'une attaque boîte noire **adaptative** (relancée sur le modèle durci) : "
          f"**{pct(at['attaque_adaptative']['ASR'])}**",
          "", "## 5. Comparaison des scénarios", "",
          "| Scénario | Accuracy | Recall attaques | F1 | FPR légitime |", "|---|---|---|---|---|"]
    for k, v in R["scenarios"].items():
        L.append(f"| {k} | {v['accuracy']:.4f} | {pct(v['recall'])} | {v['f1']:.4f} | {pct(v['fpr'])} |")
    L += ["", "## 6. ASR selon le budget ε", "",
          "| ε | " + " | ".join(k for k in R["courbes_epsilon"] if k != "epsilon") + " |",
          "|---" * len(R["courbes_epsilon"]) + "|"]
    for i, e in enumerate(R["courbes_epsilon"]["epsilon"]):
        L.append(f"| {e} | " + " | ".join(pct(v[i]) for k, v in R["courbes_epsilon"].items() if k != "epsilon") + " |")
    L += ["", "## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in sorted(C.FIG_DIR.glob("*.png"))]
    (C.RESULTS_DIR / "RESULTATS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="exécution rapide (échantillons réduits)")
    main(**vars(ap.parse_args()))
