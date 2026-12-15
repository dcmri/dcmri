import numpy as np

import dcmri as dc


def test_kidney():
    dt = 1.5
    ca = np.ones(20)
    
    p = {
        'F_p_ki': 0.01, 
        'v_p_ki': 0.2, 
        'F_u': 0.005, 
        'FF': 0.005 / 0.01,
        'T_u': 120, 
        'h_u': [1,2,3,4,3,2,1],
        'vol': 150,
        'ffc': 0.8,
        'T_gc': 2, 
        'T_pcv': 4, 
        'T_pt': 8, 
        'T_lh': 20, 
        'T_dt': 15, 
        'T_cd': 10,
    }

    p['E_ki'] = p['FF'] / (1 + p['FF'])

    pm = {k: v for k, v in p.items() if k in ['F_p_ki', 'v_p_ki', 'FF', 'T_u']}
    C = dc.conc_kidney_2cf(ca, dt=dt, **pm)
    assert round(C[1, 10], 2) == 0.02

    pm = {k: v for k, v in p.items() if k in ['v_p_ki', 'F_u', 'T_u']}
    C = dc.conc_kidney_hf(ca, dt=dt, **pm)
    assert round(C[1, 10], 2) == 0.07

    pm = {k: v for k, v in p.items() if k in ['F_p_ki', 'v_p_ki', 'FF', 'h_u']}
    C = dc.conc_kidney_fn(ca, dt=dt, **pm)
    assert round(C[1, 10], 2) == 0.02
    C = dc.conc_kidney_fn(ca, t=dt*np.arange(ca.size), **pm)
    assert round(C[1, 10], 2) == 0.01

    pm = {k: v for k, v in p.items() if k in ['F_p_ki', 'E_ki', 'ffc', 'T_gc', 'T_pcv', 'T_pt', 'T_lh', 'T_dt', 'T_cd']}
    Ccor, Cmed = dc.conc_kidney_cm9(ca, dt=dt, **pm)
    assert round(Ccor[-1, -1], 3) == 0.015
    assert round(Cmed[-1, -1], 3) == 0.005



if __name__=='__main__':
    test_kidney()