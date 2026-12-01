# -*- coding: utf-8 -*-
"""
PARCOURS DE DIAGNOSTIC EN DEUX ÉTAPES (confirmation par l'utilisateur) — logique de l'écran, indépendante de l'interface.
  étape 1 (avant confirmation) : nom, symptômes en puces courtes, cultures, diagnostics proches, question « est-ce bien ça ? »
  étape 2 (après « oui »)       : dégâts, conditions, prévention, traitements (sans produit ni dose), confusions, sources, statut de la fiche
  « non »                       : on propose le candidat suivant ; après 3 refus -> « je ne sais pas » + conseiller
  chaque réponse de l'utilisateur est enregistrée (avec son consentement) : ce sont des étiquettes de terrain pour réentraîner le modèle.
Entrées : d = résultat de inference_v3.decider/predire ; fiches = fiches_toutes.json ; taxo = taxonomie.
"""
import json, time, re
from questions import QUESTIONS, verifier
CULTURES_FR = {'maize': 'maïs', 'sorghum': 'sorgho', 'millet': 'mil', 'rice': 'riz', 'wheat': 'blé', 'tomato': 'tomate', 'potato': 'pomme de terre', 'eggplant': 'aubergine', 'pepper': 'poivron / piment',
  'bean': 'haricot', 'coffee': 'café', 'cacao': 'cacao', 'banana': 'banane', 'groundnut': 'arachide', 'cotton': 'coton', 'citrus': 'agrumes', 'okra': 'gombo', 'sugarcane': 'canne à sucre', 'cabbage': 'chou',
  'cucumber': 'concombre', 'soybean': 'soja', 'grape': 'vigne', 'apple': 'pommier', 'peach': 'pêcher', 'cherry': 'cerisier', 'strawberry': 'fraisier', 'lettuce': 'laitue', 'onion': 'oignon', 'papaya': 'papayer',
  'guava': 'goyavier', 'tea': 'thé', 'sunflower': 'tournesol', 'pumpkin': 'courge', 'betel': 'bétel', 'blackgram': 'ourd (haricot mungo noir)', 'blueberry': 'myrtille', 'raspberry': 'framboisier', 'chinese_cabbage': 'chou chinois', 'batol_gourd': 'gourde (bottle gourd)'}

def nom_lisible(c):
    """nom de repli pour une classe sans fiche rédigée : « aubergine : cercospora leaf spot » (le nom français viendra avec la fiche)"""
    cu, _, suf = c.partition('__')
    return (suf.replace('_', ' ') if cu == 'ravageur' else f"{CULTURES_FR.get(cu, cu)} : {suf.replace('_', ' ')}") if suf else c
MAX_PUCES, MAX_CAR = 5, 150
CULT = {'maize': 'maïs', 'sorghum': 'sorgho', 'millet': 'mil', 'rice': 'riz', 'wheat': 'blé', 'tomato': 'tomate', 'potato': 'pomme de terre', 'eggplant': 'aubergine', 'pepper': 'poivron / piment',
        'bean': 'haricot', 'coffee': 'café', 'cacao': 'cacao', 'banana': 'banane', 'groundnut': 'arachide', 'cotton': 'coton', 'citrus': 'agrumes', 'okra': 'gombo', 'sugarcane': 'canne à sucre'}
SEUIL_REFUS = 3

def _t(x): return x['texte'] if isinstance(x, dict) else (x or '')
def _marque(x): return ' ⚠' if isinstance(x, dict) and 'relecture' in x.get('sources', []) else ''
def court(texte, n=MAX_CAR):
    """première phrase, tronquée proprement"""
    p = re.split(r'(?<=[.;])\s', texte.strip())[0].rstrip('.;')
    return p if len(p) <= n else p[:n].rsplit(' ', 1)[0] + '…'

def carte_courte(f):
    """fiche complète -> puces pour le mobile"""
    puces = [f"{s['organe']} : {court(s['texte'])}" for s in f.get('symptomes', [])][:MAX_PUCES]
    return dict(symptomes=puces, cultures=[CULT.get(c, c) for c in f.get('cultures_hotes', [])], nom_scientifique=f['agent'].get('nom_scientifique', ''))

AVERTISSEMENT = "Proposition du modèle, pas un diagnostic confirmé : seule une analyse ou l'avis d'un expert agricole confirme."

def _special(classe, fiches):
    f = fiches.get(classe)
    return f if f and f.get('statut_fiche') in ('sain', 'non_presentee') else None

def etape1(candidat, fiches, d=None):
    c = candidat; f = fiches.get(c)
    if _special(c, fiches) and f['statut_fiche'] == 'sain':
        return dict(etape=1, mode='sain', classe=c, titre='Aucun problème reconnu', message=f['message_special'], boutons=['oui_cest_bien_ca', 'non_voir_autres', 'je_ne_sais_pas'], avertissement=AVERTISSEMENT)
    nom = (_t(f['nom_affiche'].get('fr')) if f and f.get('nom_affiche') else '') or nom_lisible(c)
    e = dict(etape=1, classe=c, titre=nom, fiche_disponible=bool(f and f['statut_fiche'] != 'a_rediger'))
    if f:
        e.update(carte_courte(f)); e['proches'] = (f.get('confusions_proches') or [])[:3]
        e['confusions'] = [_t(x).split(' : ')[0].strip() if ' : ' in _t(x) else court(_t(x), 110) for x in f.get('confusions', [])]   # carte courte : seulement le NOM de la confusion (le détail est à l'étape 2)
        e['avertissement'] = AVERTISSEMENT + ('' if f['statut_fiche'] == 'validee' else (' Fiche en cours de rédaction.' if f['statut_fiche'] == 'a_rediger' else ' Fiche à valider par un agronome.')) + (' Confiance faible pour ce diagnostic.' if f.get('confiance_diagnostic') == 'faible' else '')
    if d: e['confiance'] = round(dict(d['candidats']).get(c, 0), 2) or None
    e['questions'] = [q['q'] for q in QUESTIONS.get(c, [])]      # facultatif : 3 questions oui/non/je ne sais pas ; elles aident à confirmer, elles ne prouvent rien
    e['question'] = "Votre plante ressemble-t-elle à cette description ?"
    e['boutons'] = ['oui_cest_bien_ca', 'non_voir_autres', 'je_ne_sais_pas']
    return e

def etape2(classe, fiches):
    f = fiches.get(classe)
    if f and f.get('statut_fiche') == 'sain': return dict(etape=2, classe=classe, contenu_indisponible=True, message=f['message_special'])
    if f and f.get('statut_fiche') == 'non_presentee': return dict(etape=2, classe=classe, contenu_indisponible=True, message="Je ne peux pas présenter de conclusion pour ce cas. Montrez la plante à un conseiller agricole.")
    if not f or f['statut_fiche'] == 'a_rediger':
        return dict(etape=2, classe=classe, contenu_indisponible=True, message="La fiche de cette maladie est en cours de rédaction. Montrez la plante à un conseiller agricole.")
    return dict(etape=2, classe=classe, titre=_t(f['nom_affiche'].get('fr')) or nom_lisible(classe), statut_fiche=f['statut_fiche'],
        degats=_t(f.get('degats')), conditions=_t(f.get('conditions_favorables')), prevention=[_t(p) + _marque(p) for p in f.get('prevention', [])],
        traitements=_t(f.get('lutte_chimique_note')), avertissement=AVERTISSEMENT, confusions=[_t(x) for x in f.get('confusions', [])], sources=[s['titre'] for s in f.get('sources', []) if s['url']],
        a_sourcer=any('relecture' in p.get('sources', []) for p in f.get('prevention', []) if isinstance(p, dict)))

class Parcours:
    """état d'un diagnostic : liste de candidats à présenter, un à la fois (ou deux côte à côte si 'hésitation')"""
    def __init__(self, d, fiches, culture=None, photo_id=None, consentement=False):
        self.d, self.fiches, self.culture, self.photo_id, self.consent, self.refus, self.journal = d, fiches, culture, photo_id, consentement, 0, []
        self.file = [c for c, _ in d['candidats'] if not (fiches.get(c) and fiches[c].get('statut_fiche') == 'non_presentee')]; self.i = 0   # classes non présentées : jamais proposées
        premier = d['candidats'][0][0] if d['candidats'] else None
        top_refuse = bool(premier and fiches.get(premier) and fiches[premier].get('statut_fiche') == 'non_presentee')   # le meilleur candidat est non présentable : on ne promeut pas un candidat à 5 %
        self.niveau = 'aucun' if (top_refuse and d['niveau'] in ('classe', 'hesitation')) or not self.file and d['niveau'] in ('classe', 'hesitation') else d['niveau']
    def debut(self):
        if self.niveau == 'aucun':
            if self.d.get('type_predit') == 'ravageur': return dict(etape=0, message="Je ne sais pas : insecte non reconnu. Rapprochez-vous (photo nette, de profil et de dessus, l'insecte bien visible), ou montrez-le à un conseiller agricole.")
            return dict(etape=0, message="Je ne sais pas : photo ou symptôme non reconnu. Reprenez une feuille entière, de près, bien éclairée, ou montrez la plante à un conseiller.")
        if self.niveau == 'hesitation' and len(self.file) >= 2:
            a_, b_ = (self.fiches.get(c) or {} for c in self.file[:2])
            fa, fb = a_.get('famille_symptome'), b_.get('famille_symptome')
            hyp = [(x.get('identification') or {}).get('statut') == 'hypothese' for x in (a_, b_)]
            if fa and fa == fb and any(hyp) and not all(hyp):      # ex. cercosporiose vs « tache foliaire » générique : ce ne sont pas deux maladies distinctes, on ne force pas un choix
                precis = self.file[0] if not hyp[0] else self.file[1]
                return dict(etape=1, mode='generique', message=f"Cause probable : {fa} ; la maladie précise n'est pas identifiable avec cette photo. Rapprochez-vous de la zone atteinte (dessus et dessous de la feuille), ou montrez-la à un conseiller agricole.", pistes=[etape1(precis, self.fiches)])
        if self.niveau == 'hesitation': return dict(etape=1, mode='choix', choix=[etape1(c, self.fiches) for c in self.file[:2]], question="Laquelle des deux ressemble le plus à votre plante ?")
        if self.niveau == 'famille': return dict(etape=1, mode='generique', message=f"Cause probable : {self.d['famille'][0]} ; précision insuffisante.", pistes=[etape1(c, self.fiches) for c in self.file[:3]])
        if self.niveau == 'groupe': return dict(etape=1, mode='generique', message=f"Cause probable : {self.d['groupe'][0]} ; l'espèce ou la maladie précise n'est pas identifiable avec cette photo. Rapprochez-vous de l'insecte ou du symptôme (photo nette, de profil et de dessus), ou montrez-le à un conseiller agricole.", pistes=[])   # pas de pistes : à ce niveau elles seraient trompeuses (ex. thrips pour une chenille)
        return etape1(self.file[self.i], self.fiches, self.d)
    def repondre(self, bouton, choix=None, reponses=None):
        c = choix or self.file[min(self.i, len(self.file) - 1)]
        self._log(bouton, c, reponses)
        if bouton in ('oui_cest_bien_ca', 'choisir'):
            if reponses and verifier(c, reponses) == 'incoherent' and not getattr(self, '_force', False):
                return dict(etape=1, mode='doute', classe=c, message="Vos réponses ne correspondent pas bien à cette description. Voulez-vous voir une autre possibilité ?", boutons=['non_voir_autres', 'continuer_quand_meme'])
            return etape2(c, self.fiches)
        if bouton == 'continuer_quand_meme': return etape2(c, self.fiches)
        if bouton == 'non_voir_autres':
            self.refus += 1; self.i += 1
            if self.refus >= SEUIL_REFUS or self.i >= len(self.file): return dict(etape=0, message="Je n'ai pas trouvé de correspondance sûre. Montrez la plante à un conseiller agricole ; votre photo aide à améliorer l'application.")
            return etape1(self.file[self.i], self.fiches)
        return dict(etape=0, message="D'accord. Prenez une autre photo (autre feuille, de plus près) ou demandez l'avis d'un conseiller.")
    def _log(self, bouton, c, reponses=None):
        if self.consent: self.journal.append(dict(reponses_questions=reponses, photo_id=self.photo_id, culture=self.culture, propose=c, reponse=bouton, candidats=self.d['candidats'], niveau=self.niveau, t=int(time.time())))

def texte(e):
    """rendu texte (test)"""
    if e.get('etape') == 0: return e['message']
    if e.get('mode') == 'choix': return e['question'] + '\n' + '\n'.join(f"  [{i + 1}] {x['titre']}" for i, x in enumerate(e['choix']))
    if e.get('mode') == 'generique': return e['message']
    if e['etape'] == 1:
        L = [f"■ {e['titre']}" + (f" ({e['confiance']:.0%})" if e.get('confiance') else ''), f"  {e.get('nom_scientifique', '')} | {', '.join(e.get('cultures', []))}"] + ['  • ' + p for p in e.get('symptomes', [])]
        if e.get('confusions'): L.append('  À ne pas confondre : ' + ' / '.join(e['confusions']))
        if e.get('avertissement'): L.append('  ⚠ ' + e['avertissement'])
        return '\n'.join(L + ['  ' + e['question'] + '  [Oui, c\'est bien ça] [Non, voir d\'autres] [Je ne sais pas]'])
    if e.get('contenu_indisponible'): return e['message']
    return '\n'.join([f"■ {e['titre']} — suite", '  Dégâts : ' + e['degats'], '  Conditions : ' + e['conditions'], '  Prévention :'] + ['    • ' + p for p in e['prevention']] + ['  Traitements : ' + e['traitements']])
