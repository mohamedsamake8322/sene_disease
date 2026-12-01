# -*- coding: utf-8 -*-
"""
INFÉRENCE v3 (F1d) — une photo -> diagnostic HIÉRARCHIQUE : classe précise si le modèle est sûr, sinon famille de symptôme
(« ressemble à une rouille »), sinon groupe d'agent (« probablement fongique »), sinon « je ne sais pas ».

Nouveautés par rapport à la v2 :
  * température de calibration lue dans le meta (F1d : T = 0,7) ;
  * repli hiérarchique : on additionne les probabilités des classes d'une même famille (table taxonomie) ;
  * bonus/malus « plante hôte » pour les ravageurs quand la culture est connue (doux : jamais d'exclusion) ;
  * fiche de sortie : agent scientifique, statut de l'identification (propose / hypothese / a_identifier_source), confiance, risque de fond ;
  * un fichier exporté autonome embarque la table taxonomie.

Fichiers : *_ckpt_final.pt + *_meta.json + classes_info.json (v2) ET taxonomie_classes_v3.csv (ou fichier exporté).
  python inference_v3.py --ckpt f1d_run1_ckpt_final.pt --meta f1d_run1_meta.json --info classes_info.json --taxo taxonomie_classes_v3.csv --culture tomato photo.jpg
  python inference_v3.py --ckpt ... --meta ... --info ... --taxo ... --exporter modele_app.pt
Seuils (SEUIL_*) : réglés sur champ_select puis confirmés sur champ_test (92,9 % de réponses correctes ; 50 classes de terrain, culture connue) ; à RE-VALIDER sur vos propres photos et sur les ravageurs.
"""
import argparse, csv, json
SEUIL_CLASSE, MARGE = 0.90, 0.15      # classe précise annoncée si confiance >= SEUIL_CLASSE (sinon repli) ; « incertain » si écart top1-top2 < MARGE
SEUIL_FAMILLE = 0.90                  # famille annoncée si la somme des probabilités de la famille >= SEUIL_FAMILLE
SEUIL_DEUX = 0.70                     # « hésitation » : si les deux meilleurs choix totalisent >= SEUIL_DEUX (ex. virose 42 % / sain 41 %)
SEUIL_GROUPE = 0.90                   # groupe d'agent (champignon, bactérie, virus, insecte...) annoncé si somme >= SEUIL_GROUPE
BONUS_HOTE, MALUS_HOTE = 1.5, 0.5     # ravageur : culture dans les hôtes connus -> x1,5 ; hôtes connus mais culture absente -> x0,5 ; hôtes inconnus / polyphage -> x1
FAMILLES_VAGUES = {'', '?', 'non_precise', 'autres_ravageurs'}
GROUPES_VAGUES = {'', '?', 'a_determiner'}
TF_RES = 224


def lire_taxo(chemin):
    """table taxonomie CSV -> {classe: dict}"""
    with open(chemin, encoding='utf-8', newline='') as f:
        return {r['classe']: r for r in csv.DictReader(f)}


def _hotes(r):
    return {h.strip() for h in (r.get('cultures_hotes') or '').split(',') if h.strip()}


def _famille(r):
    f = (r.get('famille_ravageur_v2') or '').strip() if r.get('type') == 'ravageur' else (r.get('famille_symptome') or '').strip()
    return f or (r.get('famille_symptome') or '').strip()


def ponderer_hotes(classes, p, taxo, culture):
    """p : liste de probabilités (même ordre que classes). Applique bonus/malus hôte aux ravageurs ; renormalise."""
    if not culture: return p
    q = list(p)
    for i, c in enumerate(classes):
        r = taxo.get(c)
        if not r or r.get('type') != 'ravageur': continue
        h = _hotes(r)
        if not h or r.get('polyphage') == 'oui' or r.get('confiance_hotes') in ('a_verifier', '', None): continue
        q[i] *= BONUS_HOTE if culture in h else MALUS_HOTE
    s = sum(q) or 1.0
    return [x / s for x in q]


def decider(classes, p, taxo, k=3, seuil_classe=SEUIL_CLASSE, marge=MARGE, seuil_famille=SEUIL_FAMILLE, seuil_groupe=SEUIL_GROUPE):
    """Logique pure (testable sans modèle). p : probabilités sur `classes` (somme 1). Retourne un dict de diagnostic."""
    ordre = sorted(range(len(classes)), key=lambda i: -p[i])
    cand = [(classes[i], p[i]) for i in ordre[:k]]
    top, top2 = p[ordre[0]], (p[ordre[1]] if len(ordre) > 1 else 0.0)
    fam, grp = {}, {}
    for c, q in zip(classes, p):
        r = taxo.get(c, {})
        f = _famille(r); g = (r.get('groupe_agent') or '').strip()
        if f not in FAMILLES_VAGUES: fam[f] = fam.get(f, 0.0) + q
        if g not in GROUPES_VAGUES: grp[g] = grp.get(g, 0.0) + q
    f1 = max(fam.items(), key=lambda kv: kv[1]) if fam else ('', 0.0)
    g1 = max(grp.items(), key=lambda kv: kv[1]) if grp else ('', 0.0)
    if top >= seuil_classe:
        niveau, statut = 'classe', ('ok' if top - top2 >= marge else 'incertain')
        if statut == 'incertain' and _famille(taxo.get(classes[ordre[0]], {})) == _famille(taxo.get(classes[ordre[1]], {})) and f1[1] >= seuil_famille:
            niveau, statut = 'famille', 'ok'      # hésite entre deux classes de la même famille : on annonce la famille
    elif f1[1] >= seuil_famille: niveau, statut = 'famille', 'ok'
    elif g1[1] >= seuil_groupe: niveau, statut = 'groupe', 'ok'
    elif top + top2 >= SEUIL_DEUX and len(cand) > 1: niveau, statut = 'hesitation', 'incertain'
    else: niveau, statut = 'aucun', 'inconnu'
    r0 = taxo.get(classes[ordre[0]], {})
    fiche = {'classe': classes[ordre[0]], 'agent': r0.get('agent_final', ''), 'groupe_agent': r0.get('groupe_agent', ''), 'famille': _famille(r0),
             'identification': r0.get('statut', ''), 'confiance_identification': r0.get('confiance', ''), 'risque_fond': r0.get('risque_fond', '')}
    return {'niveau': niveau, 'statut': statut, 'candidats': cand, 'famille': f1, 'groupe': g1, 'fiche_top1': fiche,
            'avertissements': avertissements(r0, niveau, cand)}


def avertissements(r0, niveau, cand):
    a = []
    if niveau == 'classe':
        if r0.get('statut') in ('hypothese', 'a_identifier_source'): a.append("identification de cette classe non confirmée : à vérifier par un agronome")
        if r0.get('confiance') == 'basse': a.append("classe à confiance basse dans la taxonomie")
        if r0.get('risque_fond') == 'ELEVE': a.append("classe dont le fond de l'image est un indice fort : cadrer la feuille, fond neutre")
    return a


def message(d):
    """texte lisible (français) pour l'application"""
    c1 = d['candidats'][0]
    if d['niveau'] == 'classe':
        s = f"{c1[0]} ({c1[1]:.0%})" + (" — incertain, comparer avec : " + ", ".join(f"{n} ({q:.0%})" for n, q in d['candidats'][1:]) if d['statut'] == 'incertain' else "")
    elif d['niveau'] == 'famille': s = f"Ressemble à : {d['famille'][0]} ({d['famille'][1]:.0%}). Pistes : " + ", ".join(n for n, _ in d['candidats'])
    elif d['niveau'] == 'hesitation':
        (a, pa), (b, pb) = d['candidats'][0], d['candidats'][1]
        if a.endswith('__healthy') or b.endswith('__healthy'):
            m = b if a.endswith('__healthy') else a
            s = f"Symptômes peu marqués : hésite entre plante saine et {m} ({max(pa, pb):.0%} / {min(pa, pb):.0%}). Photographier de plus près la zone suspecte, ou surveiller l'évolution."
        else: s = f"Hésite entre {a} ({pa:.0%}) et {b} ({pb:.0%}). Prendre une 2e photo (autre organe, de plus près) pour trancher."
    elif d['niveau'] == 'groupe': s = f"Cause probable : {d['groupe'][0]} ({d['groupe'][1]:.0%}) ; précision insuffisante"
    else: s = "Je ne sais pas : photo ou symptôme non reconnu. Prendre une feuille entière, de près, bien éclairée."
    return s + ("".join(f"\n  ⚠ {w}" for w in d['avertissements']))


# ---------------------------------------------------------------- modèle (torch)
def _torch():
    import torch, torch.nn as nn
    from PIL import Image
    from torchvision import transforms as T
    from transformers import AutoModel, AutoConfig
    return torch, nn, Image, T, AutoModel, AutoConfig


def creer_net(n, nc_, nt_, pretrained=True, model_id='facebook/dinov2-base'):
    torch, nn, Image, T, AutoModel, AutoConfig = _torch()
    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.bb = AutoModel.from_pretrained(model_id) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(model_id))
            d = s.bb.config.hidden_size
            s.head = nn.Linear(2 * d, n); s.aux_culture = nn.Linear(2 * d, nc_); s.aux_type = nn.Linear(2 * d, nt_)
        def forward(s, x):
            h = s.bb(pixel_values=x).last_hidden_state; f = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
            return s.head(f), s.aux_culture(f), s.aux_type(f)
    return Net()


def charger(ckpt, meta_json=None, info_json=None, taxo_csv=None, dev=None):
    torch = _torch()[0]; dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    if 'meta_app' in ck:
        meta, info, taxo = ck['meta_app'], ck.get('info', {}), ck.get('taxo', {})
        net = creer_net(len(meta['classe']), len(meta['culture']), len(meta['type']), pretrained=False)
        net.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    else:
        meta = json.load(open(meta_json)); info = json.load(open(info_json)) if info_json else {}; taxo = {}
        net = creer_net(len(meta['classe']), len(meta['culture']), len(meta['type'])); net.load_state_dict(ck['model'], strict=False)
    if taxo_csv: taxo = lire_taxo(taxo_csv)
    return net.to(dev).eval(), meta, info, taxo, dev


def exporter(net, meta, info, taxo, chemin):
    torch = _torch()[0]
    torch.save({'model': {k: v.half() for k, v in net.state_dict().items()}, 'info': info, 'taxo': taxo,
                'meta_app': {k: meta[k] for k in ('classe', 'culture', 'type', 'temperature', 'run') if k in meta}}, chemin)


def autorises(meta, info, taxo, culture=None, mode='symptome'):
    """indices autorisés. symptome : tout sauf ravageurs ; insecte : ravageurs ; tout : aucun filtre de type. Culture : classes de cette culture (+ ravageurs génériques)."""
    ok = []
    for i, c in enumerate(meta['classe']):
        pref = c.split('__')[0]; typ = (taxo.get(c) or {}).get('type') or info.get(c, 'ravageur' if pref == 'ravageur' else 'maladie')
        if mode == 'symptome' and typ == 'ravageur': continue
        if mode == 'insecte' and typ != 'ravageur': continue
        if culture and typ != 'ravageur' and pref != culture: continue
        ok.append(i)
    return ok


def predire(net, meta, info, taxo, dev, image, culture=None, mode='symptome', k=3, tta=True):
    torch, nn, Image, T, *_ = _torch()
    tf = T.Compose([T.Resize((TF_RES, TF_RES)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    im = Image.open(image) if isinstance(image, str) else image
    with torch.no_grad():
        x = tf(im.convert('RGB')).unsqueeze(0).to(dev); lo, lc, lt = net(x)
        if tta: lo2, lc2, lt2 = net(torch.flip(x, [3])); lo, lc, lt = (lo + lo2) / 2, (lc + lc2) / 2, (lt + lt2) / 2
        ok = autorises(meta, info, taxo, culture, mode)
        if not ok: raise ValueError(f"aucune classe pour culture={culture!r} mode={mode!r}")
        p = torch.softmax(lo.float()[0, ok] / float(meta.get('temperature', 1.0)), 0).cpu().tolist()
        conf_brute = float(torch.softmax(lo.float()[0], 0).max())
    classes = [meta['classe'][i] for i in ok]
    p = ponderer_hotes(classes, p, taxo, culture)
    d = decider(classes, p, taxo, k=k)
    d['culture_predite'] = meta['culture'][int(torch.softmax(lc.float()[0], 0).argmax())]; d['type_predit'] = meta['type'][int(torch.softmax(lt.float()[0], 0).argmax())]
    d['confiance_brute'] = conf_brute
    return d


if __name__ == '__main__' and 'ipykernel' not in __import__('sys').modules:   # jamais exécuté dans un notebook
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--meta'); ap.add_argument('--info'); ap.add_argument('--taxo'); ap.add_argument('--exporter')
    ap.add_argument('--culture'); ap.add_argument('--mode', default='symptome', choices=['symptome', 'insecte', 'tout']); ap.add_argument('images', nargs='*')
    a = ap.parse_args(); net, meta, info, taxo, dev = charger(a.ckpt, a.meta, a.info, a.taxo)
    if a.exporter: exporter(net, meta, info, taxo, a.exporter); print('Exporté :', a.exporter)
    for f in a.images:
        d = predire(net, meta, info, taxo, dev, f, a.culture, a.mode)
        print(f"{f}\n  [{d['niveau']}/{d['statut']}] culture prédite : {d['culture_predite']} | type prédit : {d['type_predit']}\n  {message(d)}")
