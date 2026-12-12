// IDS-Shield — logique de la page : appelle l'API Python et anime le schéma.
const $ = (id) => document.getElementById(id);
const fr = (x, d = 2) => x.toFixed(d).replace(".", ",");
const COUL = { detectee: "var(--red)", passee: "var(--amber)", bloquee_filtre: "var(--teal)" };
const REDUIT = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Les données viennent de donnees_demo.js (calculées par export_demo.py avec le vrai modèle).
const etat = { connexion: null, deguisee: false, attaque: null, filtre: false, durci: false,
               enCours: false, compteur: {} };

// nom de la combinaison de défenses active
const config = () => (etat.filtre && etat.durci ? "les_deux" : etat.filtre ? "filtre" : etat.durci ? "durci" : "aucune");

// verdict de la connexion actuelle (d'origine ou déguisée) face aux défenses actives
function verdictActuel() {
  const c = etat.connexion;
  const v = etat.attaque ? c.attaques[etat.attaque].verdicts[config()] : c.origine[config()];
  return { proba: v.proba, voisins_attaques: v.voisins, issue: v.issue };
}

const pause = (ms) => new Promise((r) => setTimeout(r, REDUIT ? 0 : ms));

function demarrer() {
  $("type").innerHTML = Object.entries(DEMO)
    .map(([t, d]) => `<option value="${t}">${t} (${d.nb_total} exemples)</option>`).join("");
  $("type").disabled = false;
  $("btn-envoyer").disabled = false;
  chargerResultats();
}

// ------------------------------------------------------------ schéma
function dessinerBarrieres() {
  const rf = $("gate-rf"), fi = $("gate-filtre");
  rf.classList.toggle("durci", etat.durci);
  rf.setAttribute("aria-pressed", etat.durci);
  $("rf-state").textContent = etat.durci ? "modèle durci" : "modèle standard";
  fi.classList.toggle("off", !etat.filtre);
  fi.setAttribute("aria-pressed", etat.filtre);
  $("filtre-state").textContent = etat.filtre ? "activé" : "désactivé";
}

function effacerArrets() {
  $("gate-rf").classList.remove("stop-red");
  $("gate-filtre").classList.remove("stop-teal");
  $("server").classList.remove("hit");
  $("server-sub").textContent = "protégé";
}

function animerPaquet(verdict) {
  // le paquet part du pirate et s'arrête là où il est arrêté
  const arrivee = { detectee: 272, bloquee_filtre: 552, passee: 872 }[verdict.issue];
  const paquet = $("packet"), fil = $("wire-live");
  const couleur = etat.deguisee ? "var(--amber)" : "var(--red)";
  paquet.style.setProperty("--c", couleur);
  fil.style.setProperty("--c", couleur);
  $("pkt-text").textContent = `${etat.connexion.label}${etat.deguisee ? " · déguisé" : ""}`;
  paquet.setAttribute("opacity", 1);
  effacerArrets();
  $("rf-read").textContent = "P(attaque) …";
  $("filtre-read").textContent = "voisins attaques …";

  return new Promise((fin) => {
    const depart = 150, duree = REDUIT ? 0 : (arrivee - depart) * 2.2;
    const t0 = performance.now();
    function pas(t) {
      const k = duree ? Math.min((t - t0) / duree, 1) : 1;
      const x = depart + (arrivee - depart) * (1 - Math.pow(1 - k, 3));
      paquet.setAttribute("transform", `translate(${x},150)`);
      fil.setAttribute("x2", x);
      if (x >= 272) $("rf-read").textContent = `P(attaque) ${fr(verdict.proba)}`;
      if (x >= 552)
        $("filtre-read").textContent = etat.filtre ? `voisins attaques ${Math.round(verdict.voisins_attaques * 100)} %` : "pas de contrôle";
      if (k < 1) return requestAnimationFrame(pas);
      if (x < 552) $("filtre-read").textContent = "non atteint";
      if (verdict.issue === "detectee") $("gate-rf").classList.add("stop-red");
      if (verdict.issue === "bloquee_filtre") $("gate-filtre").classList.add("stop-teal");
      if (verdict.issue === "passee") { $("server").classList.add("hit"); $("server-sub").textContent = "compromis"; }
      fin();
    }
    requestAnimationFrame(pas);
  });
}

function afficherVerdict(v, info = {}) {
  const c = etat.connexion, p = fr(v.proba);
  let mot, pourquoi;
  if (v.issue === "bloquee_filtre") {
    mot = "Bloquée par IDS-Shield";
    pourquoi = `Le Random Forest la laissait passer (P = ${p}), mais ${Math.round(v.voisins_attaques * 100)} % de ses 10 voisins les plus proches sont des attaques : le filtre l'arrête.`;
  } else if (v.issue === "passee") {
    mot = "Intrusion réussie";
    pourquoi = `P(attaque) = ${p}, sous le seuil de 0,5 : la même attaque passe pour du trafic normal et atteint le serveur.` +
      (etat.filtre ? "" : " Activez une barrière en cliquant dessus.");
  } else if (info.aucunDeguisement) {
    mot = "Attaque détectée";
    pourquoi = `Après ${info.requetes} requêtes, le pirate n'a trouvé aucun déguisement qui passe ces barrières.`;
  } else if (etat.deguisee) {
    mot = "Attaque détectée";
    pourquoi = etat.durci ? `Le modèle durci reconnaît le déguisement (P = ${p}).` : `Le déguisement n'a pas suffi (P = ${p}).`;
  } else {
    mot = "Attaque détectée";
    pourquoi = `Connexion « ${c.label} » : le Random Forest donne ${p} de probabilité d'attaque. Elle s'arrête à la première barrière.`;
  }
  $("verdict").dataset.issue = v.issue;
  $("v-word").textContent = mot;
  $("v-why").textContent = pourquoi;
}

// ------------------------------------------------------------ courbe
function animerCourbe(courbe) {
  // l'axe s'arrête au nombre de requêtes réellement utilisées (au moins 10)
  const n_max = Math.max(courbe.length, 10);
  const X = (i) => 40 + (i / (n_max - 1)) * 470, Y = (p) => 170 - p * 160;
  const ligne = $("ch-line"), point = $("ch-dot");
  $("ch-x1").textContent = n_max;
  const finale = courbe[courbe.length - 1];
  const couleur = finale < 0.5 ? "var(--amber)" : "var(--red)";
  point.style.setProperty("--c", couleur);
  point.setAttribute("opacity", 1);
  return new Promise((fin) => {
    const duree = REDUIT ? 0 : 1400, t0 = performance.now();
    function pas(t) {
      const k = duree ? Math.min((t - t0) / duree, 1) : 1;
      const n = Math.max(1, Math.round(courbe.length * k));
      let d = "";
      for (let i = 0; i < n; i++) d += `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(courbe[i]).toFixed(1)}`;
      ligne.setAttribute("d", d);
      point.setAttribute("cx", X(n - 1)); point.setAttribute("cy", Y(courbe[n - 1]));
      $("cnt").textContent = n;
      $("cnt-p").textContent = fr(courbe[n - 1]);
      if (k < 1) return requestAnimationFrame(pas);
      fin();
    }
    requestAnimationFrame(pas);
  });
}

function viderCourbe() {
  $("ch-line").setAttribute("d", "");
  $("ch-dot").setAttribute("opacity", 0);
  $("cnt").textContent = "0";
  $("cnt-p").textContent = "—";
}

function afficherChangements(liste) {
  const val = (v, taux) => (taux ? fr(v) : Math.round(v).toLocaleString("fr-FR"));
  const c = etat.connexion;
  $("changes-body").innerHTML = liste.map((m) =>
    `<tr><td>${m.variable}</td><td class="r">${val(m.avant, m.taux)}</td><td class="r up">${val(m.apres, m.taux)}</td></tr>`).join("") +
    `<tr class="fixed"><td>protocole, service, état TCP, contenu</td><td class="r">${c.protocole} / ${c.service} / ${c.flag}</td><td class="r">inchangés</td></tr>`;
  $("changes-note").textContent = `${liste.length} variables modifiées sur 22 autorisées. Compteurs entiers, taux arrondis au centième : le trafic reste réaliste.`;
  $("changes").hidden = liste.length === 0;
}

// ------------------------------------------------------------ actions
function occupe(oui) {
  etat.enCours = oui;
  $("btn-envoyer").disabled = oui;
  $("btn-pirate").disabled = oui || !etat.connexion;
}

$("btn-envoyer").addEventListener("click", async () => {
  occupe(true);
  const t = $("type").value, liste = DEMO[t].connexions;
  etat.compteur[t] = ((etat.compteur[t] ?? -1) + 1) % liste.length;   // une autre connexion à chaque clic
  etat.connexion = liste[etat.compteur[t]];
  etat.attaque = null;
  etat.deguisee = false;
  const c = etat.connexion;
  $("conn").innerHTML = `<b>${c.protocole}</b> vers le service <b>${c.service}</b>, état TCP <b>${c.flag}</b><br>` +
    `${c.octets.toLocaleString("fr-FR")} octets envoyés, ${c.count} connexions récentes vers la même machine`;
  $("changes").hidden = true;
  viderCourbe();
  const v = verdictActuel();
  await animerPaquet(v);
  afficherVerdict(v);
  occupe(false);
});

$("btn-pirate").addEventListener("click", async () => {
  occupe(true);
  const bouton = $("btn-pirate");
  bouton.textContent = "Le pirate interroge le système…";
  bouton.classList.add("busy");
  viderCourbe();
  await pause(500);
  etat.attaque = config();                      // le pirate attaque les barrières actives
  const r = etat.connexion.attaques[etat.attaque];
  bouton.textContent = "Lancer le pirate";
  bouton.classList.remove("busy");
  await animerCourbe(r.courbe);
  etat.deguisee = r.changements.length > 0;
  afficherChangements(r.changements.map(([variable, avant, apres, taux]) => ({ variable, avant, apres, taux })));
  const v = verdictActuel();
  await animerPaquet(v);
  afficherVerdict(v, { aucunDeguisement: !etat.deguisee, requetes: r.requetes });
  occupe(false);
});

async function basculer(quoi) {
  if (etat.enCours) return;
  etat[quoi] = !etat[quoi];
  dessinerBarrieres();
  if (!etat.connexion) return;
  occupe(true);
  const v = verdictActuel();
  await animerPaquet(v);
  afficherVerdict(v);
  occupe(false);
}
for (const [id, quoi] of [["gate-rf", "durci"], ["gate-filtre", "filtre"]]) {
  $(id).addEventListener("click", () => basculer(quoi));
  $(id).addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); basculer(quoi); } });
}


// ------------------------------------------------------------ résultats
function chargerResultats() {
  const R = RESULTATS;
  $("res-lead").textContent = `1 000 attaques et 1 000 connexions normales du jeu de test, ε = ${fr(R.epsilon)}. ` +
    "Avec le modèle durci, le pirate relance son attaque contre la défense.";
  const lignes = Object.entries(R.scenarios).map(([nom, m]) => {
    const c = m.recall < 0.5 ? "var(--red)" : "var(--teal)";
    return `<div class="srow"><div class="name">${nom}</div><div class="bar"><span style="width:0;--c:${c}" data-w="${(m.recall * 100).toFixed(1)}"></span></div>` +
      `<div class="val">${fr(m.recall * 100, 1)} %</div><div class="fp">${fr(m.fpr * 100, 1)} % normales bloquées</div></div>`;
  });
  $("scen").innerHTML = `<div class="srow head"><div>Scénario</div><div>Attaques détectées</div><div></div><div></div></div>` + lignes.join("");
  const t = R.temps_ms_1000;
  $("res-note").textContent = `Temps pour 1 000 connexions : ${Math.round(t.modele_seul)} ms avec le modèle seul, ${Math.round(t.avec_filtre)} ms avec le filtre.`;
  // les barres se remplissent quand la section devient visible
  new IntersectionObserver((entrees, obs) => {
    if (!entrees[0].isIntersecting) return;
    document.querySelectorAll(".srow .bar span").forEach((s) => (s.style.width = s.dataset.w + "%"));
    obs.disconnect();
  }, { threshold: 0.3 }).observe($("scen"));
}

dessinerBarrieres();
demarrer();
