"""Debugging tool - not part of the formal test suite"""

import dcmri as dc


def _test_instance(cls: type[dc.Module], state: dict):
    try:
        model = cls()
        model.set(state)
    except dc.InvalidState as e:
        print(e)
        return
    print(model.inputs)
    print(model.outputs)

    data = model.dummy_data() 
    try:
        results = model.run(data)
    except RuntimeError as e:
        print(e)
        return
    model.plot(data, results)

def _test_kinetics_kidney():
    state = {'kinetics': 'PCF', 'whole_body': True}
    _test_instance(dc.KineticsKidney, state)

def _test_kinetics_kidneys():
    state = {'kinetics': 'PCF', 'whole_body': True}
    _test_instance(dc.KineticsKidneys, state)

def _test_kinetics_cortmed():
    state = {'kinetics': '7C'}
    _test_instance(dc.KineticsCortMed, state)

def _test_kinetics_tissue_x():
    state = {'kinetics': 'NX'}
    _test_instance(dc.KineticsTissueX, state)

def _test_kinetics_liver():
    state = {'whole_body': False, 'kinetics': '2I-IC-HF', 'non_stationary': 'U'}
    _test_instance(dc.KineticsLiver, state)



def _test_conc_kidney_instance():
    state = dc.ConcKidney._default_state
    _test_instance(dc.ConcKidney, state)

def _test_conc_aorta_kidneys_instance():
    state = dc.ConcAortaKidneys._default_state
    _test_instance(dc.ConcAortaKidneys, state)

def _test_flux_aorta_instance():
    state = {'organs': 'comp', 'heartlung': 'chain', 'renal_arteries': 'pass', 'kidneys': 'pass', 'liver': 'pass', 'lagut': 'plucom', 'veins': 'comp', 'bolus': 'dual', 'bolus_dispersion': 'comp'}
    _test_instance(dc.FluxAorta, state)



def _test_forward_aorta_instance():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SR-SS', 'tof_corr': False, 'magnitude': True, 'trigger': False, 'calibrate': False, 'baseline': 'measured', 'organs': 'comp', 'heartlung': 'pfcomp', 'renal_arteries': None, 'kidneys': 'plug', 'liver': 'plug', 'lagut': 'chain', 'veins': 'pass', 'bolus': 'dual', 'bolus_dispersion': None}
    _test_instance(dc.Aorta, state)

def _test_forward_aorta_kidneys_instance():
    state = {'inflow': 'none', 'sequence': '3D-DE-EPI', 'tof_corr': False, 'magnitude': False, 'trigger': True, 'calibrate': True, 'water_exchange': 'F', 'baseline': 'measured', 'bolus': 'single', 'bolus_dispersion': None, 'heartlung': 'comp', 'organs': 'comp', 'kidneys': 'HFU', 'veins': 'chain', 't1_relaxation_ao': 'lin', 't1_relaxation_lk': 'lin', 't1_relaxation_rk': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_lk': 'lin', 't2_relaxation_rk': 'lin', 't2s_relaxation_ao': 'quad', 't2s_relaxation_lk': 'lin', 't2s_relaxation_rk': 'lin'}
    _test_instance(dc.AortaKidneys, state)

def _test_forward_aorta_liver_instance():
    state = {'inflow': 'none', 'sequence': '3D-SPGR-SS', 'tof_corr': False, 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'bolus': 'single', 'heartlung': 'pfcomp', 'organs': 'comp', 'lagut': 'comp', 'liver': '1I-EC', 'non_stationary': None, 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'lin'}
    _test_instance(dc.AortaLiver, state)

def _test_forward_aorta_portal_liver_instance():
    state = {'inflow': 'none', 'sequence': 'ZTE-3D-SPGR-SS', 'tof_corr': True, 'magnitude': False, 'trigger': False, 'calibrate': True, 'water_exchange': 'R', 'baseline': 'literature', 'bolus': 'double', 'heartlung': 'chain', 'organs': '2cxm', 'liver': '1I-IC-U', 'non_stationary': 'U', 't1_relaxation_ao': 'lin', 't1_relaxation_pv': None, 't1_relaxation_li': 'lin', 't2_relaxation_ao': None, 't2_relaxation_pv': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': None, 't2s_relaxation_pv': 'quad', 't2s_relaxation_li': 'quad'}
    _test_instance(dc.AortaPortalLiver, state)

def _test_forward_aorta_liver_split_instance():
    state = {'sequence': '2D-SPGR-SS', 'tof_corr': False, 'inflow': 'pool', 'magnitude': False, 'trigger': False, 'calibrate': False, 'water_exchange': 'R', 'baseline': 'measured', 'bolus': 'double', 'heartlung': 'pfcomp', 'organs': '2cxm', 'lagut': 'plucom', 'liver': '1I-IC-HF', 'non_stationary': 'UE', 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'lin'}
    _test_instance(dc.AortaLiverSplit, state)

def _test_forward_aorta_liver_drug_instance():
    state = {'inflow': 'none', 'sequence': '3D-SPGR-SS', 'tof_corr': False, 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'bolus': 'single', 'heartlung': 'pfcomp', 'organs': 'comp', 'lagut': 'comp', 'liver': '1I-IC','non_stationary': None, 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'lin'}
    _test_instance(dc.AortaLiverDrug, state)

def _test_forward_aorta_liver_split_drug_instance():
    state = {'sequence': '3D-SPGR-SS', 'tof_corr': False, 'inflow': 'none', 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'bolus': 'single', 'heartlung': 'pfcomp', 'organs': 'comp', 'lagut': 'comp', 'liver': '1I-EC', 'non_stationary': None, 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'lin'}
    _test_instance(dc.AortaLiverSplitDrug, state)

def _test_forward_liver_instance():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'pool', 'sequence': 'ZTE-3D-SPGR-SS', 'magnitude': False, 'trigger': True, 'calibrate': False, 'water_exchange': 'N', 'baseline': 'measured', 'kinetics': '1I-IC', 'non_stationary': None}
    _test_instance(dc.Liver, state)

def _test_forward_kidney_instance():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': 'ZTE-3D-IR-SPGR-SS', 'magnitude': False, 'trigger': False, 'calibrate': False, 'compartments': ('bc', 'u'), 'baseline': 'literature', 'kinetics': '2PF'}
    _test_instance(dc.Kidney, state)

def _test_forward_tissue_x_instance():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SPGR-SS', 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'FF', 'kinetics': '2CX', 'baseline': 'literature'}
    _test_instance(dc.TissueX, state)

def _test_forward_tissue_ls_instance():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SPGR-SS', 'magnitude': True, 'trigger': False, 'calibrate': False, 'baseline': 'literature'}
    _test_instance(dc.TissueLS, state)

def _test_forward_cortmed_instance():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'sequence': '3D-SPGR-SS', 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'kinetics': '7C'}
    _test_instance(dc.CortMed, state)

def _test_inverse_aorta_kidneys():
    state = {'inflow': 'none', 'sequence': '3D-SPGR-SS', 'tof_corr': False, 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'heartlung': 'pfcomp', 'organs': 'comp', 'kidneys': '2CF', 'bolus': 'single','t1_relaxation_ao': 'lin', 't1_relaxation_lk': 'lin', 't1_relaxation_rk': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_lk': 'lin', 't2_relaxation_rk': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_lk': 'lin', 't2s_relaxation_rk': 'lin'}
    _test_instance(dc.InverseAortaKidneys, state)

def _test_inverse_aorta_portal_liver():
    state = {'inflow': 'none', 'sequence': '3D-SPGR-SS', 'tof_corr': False, 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'bolus': 'single', 'heartlung': 'pfcomp', 'organs': 'comp', 'liver': '1I-EC', 'non_stationary': None, 't1_relaxation_ao': 'lin', 't1_relaxation_pv': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_pv': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_pv': 'lin', 't2s_relaxation_li':'lin'}
    _test_instance(dc.InverseAortaPortalLiver, state)

def _test_inverse_aorta():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SR-SS', 'tof_corr': False, 'magnitude': False, 'trigger': True, 'calibrate': True, 'baseline': 'measured', 'heartlung': 'comp', 'organs': 'comp', 'kidneys': 'plug', 'liver': 'plug', 'lagut': 'pass', 'bolus': 'double'} 
    _test_instance(dc.InverseAorta, state)

def _test_inverse_aorta_liver_drug():
    state = {'inflow': 'pool', 'sequence': 'ZTE-3D-SPGR-SSI', 'tof_corr': False, 'magnitude': True, 'trigger': True, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'bolus': 'double', 'heartlung': 'pfcomp', 'organs': '2cxm', 'lagut': 'plucom', 'liver': '1I-IC-U', 'non_stationary': 'UE', 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'lin', 'estimate_bat': 'none'}
    _test_instance(dc.InverseAortaLiverDrug, state)

def _test_inverse_aorta_liver_split():
    state = {'sequence': '2D-SR-SPGR', 'tof_corr': False, 'inflow': 'none', 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'N', 'baseline': 'measured', 'bolus': 'dual', 'heartlung': 'pfcomp', 'organs': '2cxm', 'lagut': 'comp', 'liver': '1I-IC', 'non_stationary': None, 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'quad'}
    _test_instance(dc.InverseAortaLiverSplit, state)

def _test_inverse_aorta_liver_split_drug():
    state = {'sequence': '3D-SPGR-SS', 'tof_corr': False, 'inflow': 'none', 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'bolus': 'single', 'heartlung': 'pfcomp', 'organs': 'comp', 'lagut': 'comp', 'liver': '1I-EC', 'non_stationary': None, 't1_relaxation_ao': 'lin', 't1_relaxation_li': 'lin', 't2_relaxation_ao': 'lin', 't2_relaxation_li': 'lin', 't2s_relaxation_ao': 'lin', 't2s_relaxation_li': 'lin'}
    _test_instance(dc.InverseAortaLiverSplitDrug, state)

def _test_inverse_liver():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SPGR-SS', 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'kinetics': '1I-EC', 'non_stationary': None, 'input': True}
    _test_instance(dc.InverseLiver, state)

def _test_inverse_kidney():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'quad', 'inflow': 'pool', 'sequence': '2D-GE-EPI', 'magnitude': True, 'trigger': True, 'calibrate': True, 'water_exchange': 'F', 'baseline': 'measured', 'kinetics': 'HFU', 'aif': 'measured'}
    _test_instance(dc.InverseKidney, state)

def _test_inverse_cortmed():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'sequence': '3D-SPGR-SS', 'magnitude': True, 'trigger': False, 'calibrate': False, 'water_exchange': 'F', 'baseline': 'literature', 'kinetics': '7C'}
    _test_instance(dc.InverseCortMed, state)

def _test_inverse_tissue_x():
    state = {'t1_relaxation': 'lin', 't2_relaxation': 'lin', 't2s_relaxation': 'lin', 'inflow': 'none', 'sequence': '3D-SPGR', 'magnitude': False, 'trigger': False, 'calibrate': False, 'water_exchange': 'FF', 'kinetics': 'WV', 'baseline': 'literature'}
    _test_instance(dc.InverseTissueX, state)

def _test_inverse_tissue_ls():
    state = {'sequence': '3D-SPGR-SS', 'calibrate': True}
    _test_instance(dc.InverseTissueLS, state)

def _test_dro_parker():
    state = {}
    _test_instance(dc.Parker, state)

if __name__ == '__main__':
    # _test_kinetics_kidney()
    # _test_kinetics_cortmed()
    # _test_kinetics_kidneys()
    # _test_kinetics_tissue_x()
    # _test_kinetics_liver()
    
    # _test_conc_kidney_instance()
    # _test_conc_aorta_kidneys_instance()
    # _test_flux_aorta_instance()

    # _test_forward_cortmed_instance()
    # _test_forward_tissue_ls_instance()
    # _test_forward_tissue_x_instance()
    # _test_forward_kidney_instance()
    # _test_forward_liver_instance()
    # _test_forward_aorta_liver_split_drug_instance()
    # _test_forward_aorta_liver_drug_instance()
    # _test_forward_aorta_liver_split_instance()
    # _test_forward_aorta_portal_liver_instance()
    # _test_forward_aorta_liver_instance()
    # _test_forward_aorta_kidneys_instance()
    # _test_forward_aorta_instance()

    # _test_inverse_tissue_ls()
    # _test_inverse_tissue_x()
    # _test_inverse_cortmed()
    # _test_inverse_liver()
    # _test_inverse_kidney()
    # _test_inverse_aorta_liver_split_drug()
    # _test_inverse_aorta_liver_split()
    # _test_inverse_aorta_liver_drug()
    # _test_inverse_aorta()
    # _test_inverse_aorta_liver()
    # _test_inverse_aorta_portal_liver()
    # _test_inverse_aorta_kidneys()



    # _test_dro_parker()

    print('All module instance tests passed!!')