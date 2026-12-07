import numpy as np

from dcmri.functions_kinetics.functions_kidney import dpars_kidney
import dcmri as dc


def test_kidney():
    dt = 1.5
    ca = np.ones(20)
    
    p = {
        'F_p': 0.01, 
        'v_p': 0.2, 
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
    p = p | dpars_kidney(p)

    pm = {k: v for k, v in p.items() if k in ['F_p', 'v_p', 'FF', 'T_u']}
    C = dc.conc_kidney_2cf(ca, dt=dt, **pm)
    assert round(C[1, 10], 2) == 0.02

    pm = {k: v for k, v in p.items() if k in ['v_p', 'F_u', 'T_u']}
    C = dc.conc_kidney_hf(ca, dt=dt, **pm)
    assert round(C[1, 10], 2) == 0.07

    pm = {k: v for k, v in p.items() if k in ['F_p', 'v_p', 'FF', 'h_u']}
    C = dc.conc_kidney_fn(ca, dt=dt, **pm)
    assert round(C[1, 10], 2) == 0.02
    C = dc.conc_kidney_fn(ca, t=dt*np.arange(ca.size), **pm)
    assert round(C[1, 10], 2) == 0.01

    pm = {k: v for k, v in p.items() if k in ['F_p', 'E_ki', 'ffc', 'T_gc', 'T_pcv', 'T_pt', 'T_lh', 'T_dt', 'T_cd']}
    Ccor, Cmed = dc.conc_kidney_cm9(ca, dt=dt, **pm)
    assert round(Ccor[-1, -1], 3) == 0.015
    assert round(Cmed[-1, -1], 3) == 0.005

    # Exceptions
    dpars_kidney({'F_p': 1}, H=1)



if __name__=='__main__':
    test_kidney()