"""Paket 13: GrassFX je Geländetyp mit der zugehörigen Bodenmaske verknüpfen."""
def text(rows):
    cfg=['; Paket 13 – Vegetation auf den P12-Materialmasken']
    regions={
        'block_479_5472.kn5':('A',1.45,3.05,.10,.12,.19,.59),
        'block_475_5466.kn5':('B',1.22,2.52,.42,.33,.15,.46),
        'block_477_5474.kn5':('C',.79,1.77,.68,.57,.12,.33)}
    count=0
    for i,params in enumerate(regions.values()):
        label,lo,hi,tidy,cut,threshold,forest=params
        names=sorted('terrain_'+r['tile'] for row in rows for r in row['tiles'] if r['biome']==label)
        cfg.append(f"""
[GRASS_FX_CONFIGURATION_{label}]
SHAPE_SIZE = {lo}, {hi}
SHAPE_TIDY = {tidy}
SHAPE_CUT = {cut}
TRIM_PERIOD = {365 if i==0 else 60 if i==1 else 28}
TEXTURE_BASE_CHANCE = 1
TEXTURE_GROUP_0_CHANCE = {(.03,.055,.018)[i]}
TEXTURE_GROUP_1_CHANCE = {(.035,.035,.01)[i]}
TEXTURE_GROUP_2_CHANCE = {(.08,.095,.025)[i]}
MASK_MAIN_THRESHOLD = {threshold}

""")
        for j in range(0,len(names),64):
            batch=', '.join(names[j:j+64])
            cfg.append(f"""
[GRASS_FX_ADJUSTMENT_{count}]
MATERIALS = {batch}
MAP = {label}
USE_MULTILAYER_MASK = 1
MASK_R = 1
MASK_G = {forest}
MASK_B = 0
MASK_A = 0
""")
            count+=1
    cfg.append("""
[MATERIAL_ADJUSTMENT_...]
MATERIALS = p13_kraeuter
KEY_0 = seasonWinter
VALUE_0 = 0.105
VALUE_0_OFF = 0
KEY_1 = seasonAutumn
VALUE_1 = 0.16
KEY_2 = ksAmbient
VALUE_2 = 0.245
VALUE_2_OFF = 0.175
VALUE_1_OFF = 0
KEY_3 = ksDiffuse
VALUE_3 = 0.215
VALUE_3_OFF = 0.145
CONDITION = HD_WINTER
""")
    cfg='\n'.join(cfg)
    assert cfg.count('terrain_')==1852
    return cfg

