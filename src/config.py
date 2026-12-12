"""Réglages du projet."""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
FICHIER_DONNEES = RACINE / "data" / "KDDTrain+.txt"
DOSSIER_RESULTATS = RACINE / "results"

GRAINE = 42            # pour avoir les mêmes résultats à chaque fois
EPSILON = 0.15         # le pirate peut bouger chaque variable de 15 % au maximum
NB_REQUETES = 300      # nombre de questions que le pirate peut poser au modèle

# Le fichier NSL-KDD n'a pas d'en-tête : on donne les 43 noms nous-mêmes
COLONNES = [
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
TEXTE = ["protocol_type", "service", "flag"]                       # -> One-Hot
NOMBRES = [c for c in COLONNES[:-2] if c not in TEXTE]             # -> 0 à 1
TAUX = [c for c in NOMBRES if c.endswith("_rate")]                 # pourcentages

# Les 22 variables que le pirate peut changer en modifiant son trafic :
# la durée, les octets, et le rythme de ses connexions (compteurs et taux).
# Il ne peut pas changer le protocole, le service ni le contenu de l'attaque.
CONTROLABLES = [
    "duration", "src_bytes", "dst_bytes",
    "count", "srv_count", "dst_host_count", "dst_host_srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
