# -*- coding: utf-8 -*-
"""
DÉMO v3 = le vrai parcours de l'application : photo -> décision hiérarchique (inference_v3) -> ÉTAPE 1 (nom, symptômes, 3 questions, « Oui / Non / Je ne sais pas »)
-> ÉTAPE 2 (dégâts, conditions, prévention, traitements sans produit, sources) après confirmation. « Non » = candidat suivant (3 refus -> conseiller).
Fichiers dans le même dossier : inference_v3.py, ecran.py, questions.py, fiches_toutes.json (+ pip install gradio).
  python -u demo_gradio_v3.py --ckpt f1d_run1_ckpt_final.pt --meta f1d_run1_meta.json --info classes_info.json --taxo taxonomie_classes_v3.csv --fiches fiches_toutes.json [--partage]
Journal (si la case « J'accepte » est cochée) : journal_demo.jsonl (photo non enregistrée ; classe proposée, réponse, réponses aux questions) = étiquettes de terrain.
Les seuils sont ceux de la v3 (SEUIL_CLASSE 0,90 ...), pas de curseur : c'est le comportement réel. Le panneau « Détails techniques » montre le top-5 brut.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecran

FAM_FR = {'noctuelles': 'chenilles de noctuelles', 'noctuelles_vers_gris': 'chenilles de noctuelles', 'foreurs_lepidopteres': 'chenilles foreuses', 'papillons_chenilles_autres': 'chenilles',
          'thrips': 'thrips', 'pucerons': 'pucerons', 'punaises_mirides': 'punaises', 'cicadelles_delphacides': 'cicadelles', 'acariens': 'acariens', 'cochenilles_aleurodes': 'cochenilles / aleurodes',
          'taches_foliaires': 'taches sur les feuilles', 'rouilles': 'rouilles', 'mildious_oidiums': 'mildiou / oïdium'}
GRP_FR = {'champignon': 'un champignon', 'bacterie': 'une bactérie', 'virus': 'un virus', 'insecte': 'un insecte', 'acarien': 'un acarien'}
def fr(x, tab): return tab.get(x, str(x).replace('_', ' '))
REP = {'Oui': 'oui', 'Non': 'non', 'Je ne sais pas': '?', None: '?'}


def md_carte(e):
    L = [f"### {e['titre']}" + (f"  ·  confiance du modèle {e['confiance']:.0%}" if e.get('confiance') else '')]
    if e.get('nom_scientifique'): L.append(f"*{e['nom_scientifique']}*" + (f"  ·  cultures : {', '.join(e['cultures'])}" if e.get('cultures') else ''))
    if e.get('symptomes'): L += ['', '**Symptômes**'] + [f'- {p}' for p in e['symptomes']]
    if e.get('confusions'): L += ['', '**À ne pas confondre avec** : ' + ' ; '.join(e['confusions'])]
    if e.get('avertissement'): L += ['', f"> ⚠ {e['avertissement']}"]
    return '\n'.join(L)

def md_etape2(e):
    if e.get('contenu_indisponible'): return f"### {e.get('titre', '')}\n{e['message']}"
    L = [f"## {e['titre']} — après confirmation", f"> ⚠ {e['avertissement']}"]
    for t, k in (('Dégâts', 'degats'), ('Conditions favorables', 'conditions'), ('Traitements', 'traitements')):
        if e.get(k): L += ['', f'**{t}** : {e[k]}']
    if e.get('prevention'): L += ['', '**Prévention**'] + [f'- {p}' for p in e['prevention']]
    if e.get('confusions'): L += ['', '**À ne pas confondre avec** : ' + ' ; '.join(e['confusions'])]
    if e.get('sources'): L += ['', '**Sources** : ' + ' ; '.join(e['sources'])]
    return '\n'.join(L)

def affichage(e):
    """étape -> (markdown, boutons visibles, étiquettes des boutons de choix, questions)"""
    if e.get('etape') == 0: return e['message'], set(), ['', ''], []
    if e.get('mode') == 'choix':
        c = e['choix']; return "### Laquelle des deux ressemble le plus à votre plante ?\n\n" + '\n\n---\n\n'.join(md_carte(x) for x in c), {'c1', 'c2', 'nsp'}, [x['titre'] for x in c] + [''] * (2 - len(c)), []
    if e.get('mode') == 'generique':
        p = e.get('pistes', [])[:2]
        import re
        msg = re.sub(r'(?<=: )(\S+)(?= \()?', lambda m: m.group(1), e['message'])
        msg = re.sub(r'Cause probable : (\S+) ;', lambda m: 'Cause probable : ' + {**GRP_FR, **FAM_FR}.get(m.group(1), m.group(1).replace('_', ' ')) + ' ;', msg)
        if not p: return f'### {msg}', set(), ['', ''], []
        return f"### {msg}\n\nPistes possibles (aucune n'est assez sûre) :\n\n" + '\n\n---\n\n'.join(md_carte(x) for x in p), {'c1', 'c2', 'nsp'}, [x['titre'] for x in p] + [''] * (2 - len(p)), []
    if e.get('mode') == 'sain': return f"### {e['titre']}\n{e['message']}\n\n> ⚠ {e['avertissement']}", {'oui', 'non', 'nsp'}, ['', ''], []
    if e.get('mode') == 'doute': return f"### {e['message']}", {'non', 'force'}, ['', ''], []
    if e.get('etape') == 1: return md_carte(e) + f"\n\n**{e['question']}**", {'oui', 'non', 'nsp'}, ['', ''], e.get('questions', [])[:3]
    return md_etape2(e), set(), ['', ''], []


class App:
    def __init__(self, predire_fn, fiches, cultures, journal='journal_demo.jsonl'):
        self.predire, self.fiches, self.cultures, self.journal = predire_fn, fiches, cultures, journal

    def _sortie(self, p, e, d=None):
        md, bt, lab, qs = affichage(e); p.e = e
        dbg = ''
        if d is not None:
            dbg = (f"mode choisi automatiquement : **{d['mode_auto']}** · " if d.get('mode_auto') else '') + f"niveau : **{d['niveau']}** · statut : {d['statut']} · culture vue : {d.get('culture_predite')} · type vu : {d.get('type_predit')} · confiance brute : {d.get('confiance_brute', 0):.0%}\n\n" + '\n'.join(f"- {c} : {q:.1%}" for c, q in d['candidats'][:5])
            if d.get('famille') and d['famille'][0]: dbg += f"\n\nfamille : {fr(d['famille'][0], FAM_FR)} ({d['famille'][1]:.0%}) · groupe : {fr(d['groupe'][0], GRP_FR)} ({d['groupe'][1]:.0%})"
        import gradio as gr
        q = [gr.update(visible=True, label=f'{i + 1}. {qs[i]}', value=None) if i < len(qs) else gr.update(visible=False, value=None) for i in range(3)]
        return [md, dbg, gr.update(visible='oui' in bt), gr.update(visible='non' in bt), gr.update(visible='nsp' in bt),
                gr.update(visible='c1' in bt, value=lab[0] or 'Choix 1'), gr.update(visible='c2' in bt, value=lab[1] or 'Choix 2'), gr.update(visible='force' in bt), *q, p]

    def analyser(self, img, culture, mode, consent):
        import gradio as gr
        if img is None: return ['Dépose une photo.', '', *[gr.update(visible=False)] * 7, *[gr.update(visible=False)] * 3, None]
        cu = None if culture in (None, '(inconnue)') else culture
        if mode.startswith('Automatique'):      # l'utilisateur n'a pas à choisir : la tête « type » du modèle (maladie / ravageur / sain) oriente la recherche
            d0 = self.predire(img, cu, 'tout'); m = 'insecte' if d0.get('type_predit') == 'ravageur' else 'symptome'; d = self.predire(img, cu, m); d['mode_auto'] = m
        else:
            m = {'Symptôme sur la plante': 'symptome', 'Insecte visible': 'insecte', 'Tout (sans filtre)': 'tout'}[mode]; d = self.predire(img, cu, m)
        p = ecran.Parcours(d, self.fiches, None if culture == '(inconnue)' else culture, photo_id=str(int(time.time())), consentement=bool(consent)); p.d_aff = d
        return self._sortie(p, p.debut(), d)

    def _flush(self, p, n0):
        if p.consent and len(p.journal) > n0:
            with open(self.journal, 'a', encoding='utf-8') as f:
                for r in p.journal[n0:]: f.write(json.dumps(r, ensure_ascii=False) + '\n')

    def agir(self, p, bouton, rep=None, i=None):
        import gradio as gr
        if p is None: return ['Analyse d\'abord une photo.', '', *[gr.update(visible=False)] * 7, *[gr.update(visible=False)] * 3, None]
        n0 = len(p.journal); choix = None
        if bouton == 'choisir': src = p.e.get('choix') or p.e.get('pistes') or []; choix = src[i]['classe'] if i is not None and i < len(src) else None
        r = p.repondre(bouton, choix=choix, reponses=rep); self._flush(p, n0)
        return self._sortie(p, r, getattr(p, 'd_aff', None))

    def blocks(self):
        import gradio as gr
        with gr.Blocks(title='SmartAgri — diagnostic (démo v3)') as ui:
            gr.Markdown('## SmartAgri — démo du parcours de diagnostic\nProposition du modèle, **pas un diagnostic confirmé** : seule une analyse ou l\'avis d\'un expert confirme.')
            with gr.Row():
                with gr.Column():
                    img = gr.Image(type='pil', label='Photo'); cul = gr.Dropdown(self.cultures, value='(inconnue)', label='Culture (si connue)')
                    mode = gr.Radio(['Automatique (recommandé)', 'Symptôme sur la plante', 'Insecte visible', 'Tout (sans filtre)'], value='Automatique (recommandé)', label='Que montre la photo ?')
                    cons = gr.Checkbox(False, label="J'accepte que mes réponses (pas la photo) servent à améliorer le modèle")
                    go = gr.Button('Analyser', variant='primary')
                with gr.Column():
                    md = gr.Markdown('Dépose une photo puis clique sur « Analyser ».')
                    q = [gr.Radio(['Oui', 'Non', 'Je ne sais pas'], visible=False, label=f'Question {i + 1}') for i in range(3)]
                    with gr.Row():
                        boui = gr.Button('Oui, c\'est bien ça', visible=False, variant='primary'); bnon = gr.Button('Non, voir d\'autres', visible=False); bnsp = gr.Button('Je ne sais pas', visible=False)
                    with gr.Row():
                        bc1 = gr.Button('Choix 1', visible=False); bc2 = gr.Button('Choix 2', visible=False); bforce = gr.Button('Continuer quand même', visible=False)
                    with gr.Accordion('Détails techniques (pour toi, pas pour l\'utilisateur)', open=False): dbg = gr.Markdown('')
            st = gr.State(None)
            outs = [md, dbg, boui, bnon, bnsp, bc1, bc2, bforce, *q, st]
            go.click(self.analyser, [img, cul, mode, cons], outs)
            boui.click(lambda p, a, b, c: self.agir(p, 'oui_cest_bien_ca', [REP[a], REP[b], REP[c]] if any(x is not None for x in (a, b, c)) else None), [st, *q], outs)
            bnon.click(lambda p: self.agir(p, 'non_voir_autres'), [st], outs); bnsp.click(lambda p: self.agir(p, 'je_ne_sais_pas'), [st], outs)
            bc1.click(lambda p: self.agir(p, 'choisir', i=0), [st], outs); bc2.click(lambda p: self.agir(p, 'choisir', i=1), [st], outs)
            bforce.click(lambda p: self.agir(p, 'continuer_quand_meme'), [st], outs)
        return ui


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--meta'); ap.add_argument('--info'); ap.add_argument('--taxo'); ap.add_argument('--fiches', default='fiches_toutes.json'); ap.add_argument('--partage', action='store_true')
    a = ap.parse_args()
    import inference_v3 as I
    net, meta, info, taxo, dev = I.charger(a.ckpt, a.meta, a.info, a.taxo)
    fiches = json.load(open(a.fiches, encoding='utf-8'))
    cultures = ['(inconnue)'] + sorted({c.split('__')[0] for c in meta['classe'] if not c.startswith('ravageur__')})
    pred = lambda img, culture, mode: I.predire(net, meta, info, taxo, dev, img, culture, mode, k=5)
    App(pred, fiches, cultures).blocks().launch(share=a.partage)
