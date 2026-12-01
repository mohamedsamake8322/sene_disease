# -*- coding: utf-8 -*-
"""Questions de confirmation (oui / non / je ne sais pas), langage simple, 3 par fiche.
Chaque question : q (texte), attendu ('oui'|'non' : la réponse qui CONFIRME la maladie), role ('confirme' = trait typique, 'exclut' = trait de la maladie voisine), contre (maladie ou cause avec laquelle on la sépare), sources.
Dérivées uniquement des symptômes sourcés des fiches : pas de question sans source (sauf 'relecture', signalée)."""
def Q(q, attendu, role, contre, src): return dict(q=q, attendu=attendu, role=role, contre=contre, sources=src)
QUESTIONS = {
'maize__common_rust': [
  Q("Voyez-vous de petites pustules poudreuses brun-rouge (comme de la poudre de rouille) sur les feuilles ?", 'oui', 'confirme', 'toutes les causes sans pustules', ['wp_psorghi', 'purdue_rouilles']),
  Q("Les pustules sont-elles présentes sur les deux faces de la feuille ?", 'oui', 'confirme', 'rouille tropicale (surtout face supérieure)', ['purdue_rouilles']),
  Q("Les pustules sont-elles très petites, rondes, serrées et plutôt orange clair ?", 'non', 'exclut', 'rouille tropicale (Puccinia polysora)', ['purdue_rouilles'])],
'maize__northern_leaf_blight': [
  Q("Voyez-vous de grandes taches grises ou gris-vert, allongées en forme de cigare ?", 'oui', 'confirme', 'taches rondes ou pustules', ['wp_nclb']),
  Q("Les taches mesurent-elles plusieurs centimètres de long (jusqu'à environ 18 cm) ?", 'oui', 'confirme', 'petites taches (rouilles, autres taches foliaires)', ['wp_nclb']),
  Q("Par temps humide, les vieilles taches deviennent-elles noirâtres, comme de la suie ?", 'oui', 'confirme', 'lésions sèches sans sporulation', ['wp_nclb'])],
'tomato__late_blight': [
  Q("Les taches sont-elles brunes, d'aspect gorgé d'eau et gras, avec un bord vert pâle ou gris ?", 'oui', 'confirme', 'alternariose (taches sèches)', ['uw_tlb']),
  Q("Par temps humide, voyez-vous un duvet blanc sous la feuille, au bord des taches ?", 'oui', 'confirme', 'alternariose (pas de duvet blanc)', ['uw_tlb', 'wp_pinf']),
  Q("Les taches ont-elles des anneaux concentriques (cercles dans des cercles) ?", 'non', 'exclut', 'alternariose', ['wp_pinf', 'wp_asolani'])],
'tomato__early_blight': [
  Q("Les taches brunes à noires ont-elles des anneaux concentriques, comme une cible ?", 'oui', 'confirme', 'mildiou (pas d\'anneaux)', ['wp_asolani']),
  Q("Les premières taches sont-elles sur les feuilles les plus âgées, près du sol ?", 'oui', 'confirme', 'mildiou (atteint aussi les jeunes parties)', ['wp_asolani']),
  Q("Voyez-vous un duvet blanc sous la feuille par temps humide ?", 'non', 'exclut', 'mildiou', ['uw_tlb', 'wp_asolani'])],
'maize__streak_virus': [
  Q("Voyez-vous des stries jaunâtres le long des nervures des feuilles ?", 'oui', 'confirme', 'taches isolées, pustules', ['pestinfo_msv', 'gov_msv']),
  Q("Seules les feuilles apparues récemment sont-elles striées, les plus vieilles restant vertes ?", 'oui', 'confirme', 'carences (touchent aussi les feuilles formées avant)', ['pestinfo_msv', 'gov_msv']),
  Q("La plante est-elle rabougrie, avec des épis mal formés ou absents ?", 'oui', 'confirme', 'dégâts foliaires légers', ['pestinfo_msv', 'gov_msv'])],
'maize__fall_armyworm': [
  Q("Voyez-vous des feuilles déchiquetées, avec des trous ou des « fenêtres » translucides, surtout dans le cornet ?", 'oui', 'confirme', 'maladies foliaires', ['icipe_faw', 'ifas_faw']),
  Q("Y a-t-il des déjections humides qui ressemblent à de la sciure dans le cornet ?", 'oui', 'confirme', 'autres ravageurs du cornet', ['icipe_faw']),
  Q("Voyez-vous une chenille avec un « Y » blanc inversé sur la tête et quatre points en carré à l'arrière ?", 'oui', 'confirme', 'foreurs de tiges, légionnaire africaine', ['icipe_faw', 'ifas_faw'])],
}
QUESTIONS.update({
'tomato__bacterial_spot': [
  Q("Les taches sont-elles petites (quelques millimètres), brun foncé à noires, parfois avec le centre tombé (aspect criblé) ?", 'oui', 'confirme', 'taches larges des autres maladies', ['ifas_pp353']),
  Q("Les fruits portent-ils de petites cloques surélevées qui deviennent croûteuses ?", 'oui', 'confirme', 'alternariose, mildiou', ['ifas_pp353']),
  Q("Voyez-vous de grands anneaux concentriques sur les taches ?", 'non', 'exclut', 'alternariose, tache cible', ['ifas_pp353', 'ifas_pp351'])],
'tomato__blossom_end_rot': [
  Q("La tache est-elle au bout du fruit, à l'opposé de la tige ?", 'oui', 'confirme', 'coup de soleil (côté exposé), Helicoverpa (côté tige)', ['osu_ber']),
  Q("La tache est-elle grise à noire, sèche et un peu enfoncée ?", 'oui', 'confirme', 'pourritures molles', ['osu_ber']),
  Q("Les arrosages ont-ils été irréguliers (sol très sec puis très mouillé) ?", 'oui', 'confirme', 'maladie infectieuse', ['osu_ber'])],
'tomato__fusarium_wilt': [
  Q("Le jaunissement ou le flétrissement touche-t-il un seul côté de la plante ou d'une branche ?", 'oui', 'confirme', 'autres flétrissements', ['ncsu_fusarium']),
  Q("Les feuilles du bas jaunissent-elles d'abord, puis la plante se dégarnit ?", 'oui', 'confirme', 'carences', ['ncsu_fusarium']),
  Q("En coupant la base de la tige, voyez-vous des traînées brun clair à l'intérieur ?", 'oui', 'confirme', 'maladies foliaires', ['ncsu_fusarium'])],
'tomato__helicoverpa_armigera': [
  Q("Voyez-vous un trou dans le fruit, près de la tige, avec des excréments ?", 'oui', 'confirme', 'Tuta absoluta (mines foliaires d\'abord)', ['kalro_hear']),
  Q("Y a-t-il une chenille avec une bande blanche ondulée de chaque côté du corps ?", 'oui', 'confirme', 'autres chenilles', ['kalro_hear']),
  Q("Les fleurs ou boutons sont-ils mangés ?", 'oui', 'confirme', 'maladies du fruit', ['kalro_hear'])],
'tomato__leaf_mold': [
  Q("Voyez-vous des taches jaunâtres sur le dessus de la feuille ?", 'oui', 'confirme', 'mildiou (taches brunes)', ['umass_leafmold']),
  Q("Y a-t-il une moisissure vert olive sous la feuille, en face de ces taches ?", 'oui', 'confirme', 'oïdium (duvet blanc), mildiou (duvet blanc)', ['umass_leafmold', 'omafra_pm']),
  Q("La culture est-elle sous serre ou tunnel, avec beaucoup d'humidité ?", 'oui', 'confirme', 'maladies de plein champ', ['umass_leafmold'])],
'tomato__mosaic_virus': [
  Q("Les feuilles présentent-elles des plages claires et foncées alternées (aspect mosaïque) ?", 'oui', 'confirme', 'carences, TYLCV', ['ncsu_tobamo']),
  Q("Les jeunes pousses sont-elles rabougries ou déformées ?", 'oui', 'confirme', 'maladies fongiques', ['ncsu_tobamo']),
  Q("Les fruits mûrissent-ils de façon inégale, avec des zones plissées ou des taches brunes ?", 'oui', 'confirme', 'coup de soleil, pourriture apicale', ['ncsu_tobamo'])],
'tomato__powdery_mildew': [
  Q("Voyez-vous un duvet blanc poudreux sur le dessus des feuilles ?", 'oui', 'confirme', 'cladosporiose (moisissure sous la feuille)', ['omafra_pm']),
  Q("Les feuilles âgées ont-elles des plages jaunes qui brunissent ?", 'oui', 'confirme', 'carences', ['omafra_pm']),
  Q("Le temps est-il chaud et humide, ou la culture est-elle en stress hydrique ?", 'oui', 'confirme', 'mildiou (froid et mouillé)', ['omafra_pm'])],
'tomato__septoria_leaf_spot': [
  Q("Les taches sont-elles petites et rondes, avec un centre gris-blanc et un bord sombre ?", 'oui', 'confirme', 'alternariose (grandes taches à anneaux)', ['uiuc_septoria']),
  Q("Voyez-vous de minuscules points noirs au centre des taches ?", 'oui', 'confirme', 'tache bactérienne', ['uiuc_septoria']),
  Q("Les taches commencent-elles sur les feuilles du bas ?", 'oui', 'confirme', 'maladies commençant en haut', ['uiuc_septoria'])],
'tomato__spider_mites': [
  Q("Les feuilles ont-elles de fines ponctuations blanches ou jaunes, ou un aspect bronzé sous la feuille ?", 'oui', 'confirme', 'maladies fongiques', ['uconn_mites']),
  Q("Voyez-vous de fines toiles sous les feuilles ?", 'oui', 'confirme', 'carences', ['uconn_mites']),
  Q("En secouant la plante sur du papier blanc, de minuscules points noirs bougent-ils ?", 'oui', 'confirme', 'maladies', ['uconn_mites'])],
'tomato__sunburn': [
  Q("La tache est-elle sur le côté du fruit exposé au soleil ?", 'oui', 'confirme', 'pourriture apicale (bout du fruit)', ['umn_tomdis']),
  Q("La tache est-elle pâle (jaune à blanche), sèche comme du papier ?", 'oui', 'confirme', 'pourritures molles', ['umn_tomdis']),
  Q("Les feuilles au-dessus du fruit ont-elles été perdues (maladie, insectes, taille) ?", 'oui', 'confirme', 'maladie du fruit', ['umn_tomdis'])],
'tomato__target_spot': [
  Q("Les taches ont-elles un centre clair avec des anneaux foncés concentriques, comme une cible ?", 'oui', 'confirme', 'tache bactérienne', ['ifas_pp351']),
  Q("Les fruits ont-ils des cuvettes brunes enfoncées, parfois fissurées en étoile ?", 'oui', 'confirme', 'alternariose', ['ifas_pp351']),
  Q("Le temps est-il très chaud et humide, avec des feuilles longtemps mouillées ?", 'oui', 'confirme', 'maladies de temps frais', ['ifas_pp351'])],
'tomato__tuta_absoluta': [
  Q("Voyez-vous dans les feuilles des galeries argentées puis brunes (mines) ?", 'oui', 'confirme', 'maladies foliaires', ['icipe_tuta']),
  Q("Les fruits ont-ils un petit trou sous le calice ?", 'oui', 'confirme', 'Helicoverpa (trou plus gros)', ['icipe_tuta', 'kalro_hear']),
  Q("Voyez-vous de petits papillons nocturnes cachés dans le feuillage, ou des chenilles dans les mines ?", 'oui', 'confirme', 'autres ravageurs', ['icipe_tuta'])],
'tomato__yellow_leaf_curl_virus': [
  Q("Les plants sont-ils rabougris, avec de petites feuilles au bord jaune vif ?", 'oui', 'confirme', 'mosaïque, carences', ['ifas_tylcv']),
  Q("Voyez-vous beaucoup de petites mouches blanches sous les feuilles ?", 'oui', 'confirme', 'maladies fongiques', ['ifas_tylcv']),
  Q("Les feuilles ont-elles des plages claires et foncées alternées (mosaïque) ?", 'non', 'exclut', 'mosaïque (ToMV)', ['ncsu_tobamo'])],
})

def verifier(classe, reponses):
    """reponses : liste de 'oui'/'non'/'?' (même ordre que QUESTIONS[classe]).
    -> 'coherent' (≥2 réponses attendues, aucune contradiction), 'incoherent' (≥2 contradictions, ou toutes les réponses données contredisent), sinon 'doute'.
    Les réponses servent de CONFIRMATION, jamais de preuve autonome : le verdict ne remplace ni le modèle ni une analyse ; il sert à proposer de voir d'autres candidats."""
    qs = QUESTIONS.get(classe, [])
    if not qs or not reponses: return 'doute'
    ok = sum(1 for q, r in zip(qs, reponses) if r == q['attendu']); ko = sum(1 for q, r in zip(qs, reponses) if r in ('oui', 'non') and r != q['attendu'])
    if ko >= 2 or (ko >= 1 and ok == 0): return 'incoherent'
    return 'coherent' if ok >= 2 and ko == 0 else 'doute'
