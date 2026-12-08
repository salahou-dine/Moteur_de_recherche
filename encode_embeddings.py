"""Encodage dense du corpus et des requêtes (section 4 de la consigne).

Le calcul est long sur un processeur sans GPU : il est fait une seule fois, hors du notebook,
et le notebook recharge ensuite les fichiers .npy du dossier embeddings/.

Le travail est sauvegardé par paquets dans embeddings/parties/ : si le script est interrompu,
il suffit de le relancer, il reprend au dernier paquet terminé.

Usage :
    .venv\\Scripts\\python.exe encode_embeddings.py                      # modèle par défaut (MiniLM)
    .venv\\Scripts\\python.exe encode_embeddings.py allenai-specter queries,corpus_title   # autre modèle, titres seuls
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'Data'
EMB_DIR = ROOT / 'embeddings'
PART_DIR = EMB_DIR / 'parties'
CHUNK = 2000            # articles par paquet sauvegardé
MAX_TOKENS = 128        # titre + début du résumé : deux fois plus rapide qu'à 256, l'essentiel est au début

torch.set_num_threads(4)   # nombre de cœurs physiques


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build_texts(sep: str):
    corpus = list(read_jsonl(DATA_DIR / 'corpus.jsonl'))
    queries = list(read_jsonl(DATA_DIR / 'queries.jsonl'))
    titles = [(d.get('title') or '').strip() for d in corpus]
    abstracts = [(d.get('text') or '').strip() for d in corpus]
    # Ordre : du plus rapide au plus long, pour avoir vite de quoi travailler
    return {
        'queries': [(d.get('text') or '').strip() for d in queries],   # dans queries.jsonl, `text` est le titre
        'corpus_title': titles,
        'corpus_full': [t + sep + a for t, a in zip(titles, abstracts)],
    }


def encode_field(model, slug: str, field: str, texts):
    final = EMB_DIR / f'{slug}__{field}.npy'
    if final.exists():
        print(f'[{field}] déjà calculé : {final.name}', flush=True)
        return
    # Tri par longueur : les paquets contiennent des textes de taille voisine, donc peu de remplissage
    order = np.argsort([len(t) for t in texts], kind='stable')
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK
    t0 = time.time()
    for k in range(n_chunks):
        part = PART_DIR / f'{slug}__{field}__{k:03d}.npy'
        if part.exists():
            continue
        idx = order[k * CHUNK:(k + 1) * CHUNK]
        E = model.encode([texts[i] for i in idx], batch_size=32, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False)
        np.save(part, E.astype(np.float32))
        print(f'[{field}] paquet {k + 1}/{n_chunks} ({time.time() - t0:.0f} s)', flush=True)
    E = np.concatenate([np.load(PART_DIR / f'{slug}__{field}__{k:03d}.npy') for k in range(n_chunks)])
    out = np.empty_like(E)
    out[order] = E
    np.save(final, out)
    print(f'[{field}] terminé : {out.shape} -> {final.name}', flush=True)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'all-MiniLM-L6-v2'
    if '/' not in name:
        name = f'sentence-transformers/{name}'
    slug = name.split('/')[-1]
    PART_DIR.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(name, device='cpu')
    model.max_seq_length = MAX_TOKENS
    # SPECTER a été entraîné sur « titre [SEP] résumé »
    sep = f' {model.tokenizer.sep_token} ' if 'specter' in name else '. '
    print(f'Modèle {slug} : dimension {model.get_sentence_embedding_dimension()}, {MAX_TOKENS} tokens max', flush=True)

    fields = sys.argv[2].split(',') if len(sys.argv) > 2 else None   # ex. queries,corpus_title
    for field, texts in build_texts(sep).items():
        if fields is None or field in fields:
            encode_field(model, slug, field, texts)
    print('FIN', flush=True)


if __name__ == '__main__':
    main()
