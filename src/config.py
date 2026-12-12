"""Configuration globale du projet IDS-Shield (chemins, colonnes, hyperparamètres)."""
from pathlib import Path

# --- Chemins -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"

TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"

SEED = 42

# --- Schéma NSL-KDD (41 features + label + difficulté) -----------------------
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]

# Variables à queue lourde : transformation log1p avant normalisation
LOG_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "hot", "num_failed_logins",
    "num_compromised", "num_root", "num_file_creations", "num_access_files",
    "count", "srv_count", "dst_host_count", "dst_host_srv_count",
]

# Variables binaires (jamais perturbées : une valeur 0.37 n'a pas de sens)
BINARY = ["land", "logged_in", "root_shell", "su_attempted", "is_host_login",
          "is_guest_login"]

# Taux : valeurs dans [0, 1] arrondies au centième dans le dataset
RATE_FEATURES = [c for c in COLUMNS if c.endswith("_rate")]

# --- Modèle de menace : variables contrôlables par l'attaquant ---------------
# L'attaquant forge son propre trafic : il peut rallonger une connexion,
# ajouter du bourrage (padding), modifier le rythme de ses connexions (ce qui
# change les compteurs/taux de fenêtre temporelle). Il ne peut PAS changer le
# protocole, le service ciblé, le flag TCP ni le contenu de la charge utile
# (sinon l'attaque ne fonctionne plus).
CONTROLLABLE = [
    "duration", "src_bytes", "dst_bytes",
    "count", "srv_count", "dst_host_count", "dst_host_srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
# Contraintes monotones : on peut ajouter des octets / ralentir, jamais retirer
INCREASE_ONLY = ["duration", "src_bytes"]

# --- Hyperparamètres ---------------------------------------------------------
EPSILON = 0.15            # budget de perturbation L-infini (espace normalisé [0,1])
EPS_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
PGD_STEPS = 40
BLACKBOX_QUERIES = 300
N_ATTACK_SAMPLES = 1000   # instances malveillantes attaquées (contrainte CPU)
N_CLEAN_SAMPLES = 1000    # instances normales pour mesurer les faux positifs
GUARD_TARGET_FPR = 0.02   # taux de faux positifs visé pour calibrer le filtre
