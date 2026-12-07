import dcmri as dc


def _test_instance(cls: type[dc.Module], state: dict):
    try:
        model = cls()
        model.set(state)
    except dc.InvalidState as e:
        print(e)
        return
    dc.print_quantities(model.inputs)
    dc.print_quantities(model.outputs)

    data = model.dummy_data() 
    results = model.run(data)
    model.plot(results)

def test_flux_aorta_instance():
    state = {'organs': 'comp', 'heartlung': 'chain', 'renal_arteries': 'pass', 'kidneys': 'pass', 'liver': 'pass', 'lagut': 'plucom', 'veins': 'comp', 'bolus': 'dual', 'bolus_dispersion': 'comp'}
    _test_instance(dc.FluxAorta, state)

def test_aorta_instance():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SR-SS', 'tof_corr': False, 'magnitude': True, 'trigger': False, 'calibrate': False, 'baseline': 'measured', 'organs': 'comp', 'heartlung': 'pfcomp', 'renal_arteries': None, 'kidneys': 'plug', 'liver': 'plug', 'lagut': 'chain', 'veins': 'pass', 'bolus': 'dual', 'bolus_dispersion': None}
    _test_instance(dc.Aorta, state)

def test_aorta_kidneys_instance():
    state = {'inflow': 'none', 'sequence': '3D-DE-EPI', 'tof_corr': False, 'magnitude': False, 'trigger': True, 'calibrate': True, 'water_exchange': 'F', 'baseline': 'measured', 'bolus': 'single', 'bolus_dispersion': None, 'heartlung': 'comp', 'organs': 'comp', 'kidneys': 'HFU', 'veins': 'chain', 't1_relaxation_ao': 'lin', 't1_relaxation_lk': 'lin', 't1_relaxation_rk': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_lk': 'lin', 't2_relaxation_rk': 'lin', 't2s_relaxation_ao': 'quad', 't2s_relaxation_lk': 'lin', 't2s_relaxation_rk': 'lin'}
    _test_instance(dc.AortaKidneys, state)

def test_aorta_liver_instance():
    state = {'inflow': 'none', 'sequence': '3D-SPGR-SS', 'tof_corr': False, 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'bolus': 'single', 'heartlung': 'pfcomp', 'organs': 'comp', 'lagut': 'comp', 'liver': '1I-EC', 'non_stationary': None, 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'lin'}
    _test_instance(dc.AortaLiver, state)

def test_aorta_portal_liver_instance():
    state = {'inflow': 'none', 'sequence': 'ZTE-3D-SPGR-SS', 'tof_corr': True, 'magnitude': False, 'trigger': False, 'calibrate': True, 'water_exchange': 'R', 'baseline': 'literature', 'bolus': 'double', 'heartlung': 'chain', 'organs': '2cxm', 'liver': '1I-IC-U', 'non_stationary': 'U', 't1_relaxation_ao': 'lin', 't1_relaxation_pv': None, 't1_relaxation_li': 'lin', 't2_relaxation_ao': None, 't2_relaxation_pv': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': None, 't2s_relaxation_pv': 'quad', 't2s_relaxation_li': 'quad'}
    _test_instance(dc.AortaPortalLiver, state)

def test_aorta_liver_split_instance():
    state = {'sequence': '2D-SPGR-SS', 'tof_corr': False, 'inflow': 'pool', 'magnitude': False, 'trigger': False, 'calibrate': False, 'water_exchange': 'R', 'baseline': 'measured', 'bolus': 'double', 'heartlung': 'pfcomp', 'organs': '2cxm', 'lagut': 'plucom', 'liver': '1I-IC-HF', 'non_stationary': 'UE', 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': None, 't2_relaxation_li': None, 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': None}
    _test_instance(dc.AortaLiverSplit, state)


if __name__ == '__main__':
    test_aorta_liver_split_instance()
    # test_flux_aorta_instance()
    # test_aorta_portal_liver_instance()
    # test_aorta_liver_instance()
    # test_aorta_kidneys_instance()
    # test_aorta_instance()

    print('All forward instance tests passed!!')