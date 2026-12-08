# +--------------------------------------------------------------------------------------------------+
# |                          AortaPortalLiver - all options (n = 22)                          |
# +-------------------+-----------------------------------------------------------------+------------+
# | Key               | Values                                                          | Default    |
# +-------------------+-----------------------------------------------------------------+------------+
# | inflow            | none, pool                                                      | none       |
# | sequence          | 2D-DE-EPI, 2D-GE-EPI, 2D-SE-EPI, 2D-SPGR, 2D-SPGR-SS,           | 3D-SPGR-SS |
# |                   | 2D-SR-SPGR, 3D-DE-EPI, 3D-GE-EPI, 3D-IR-SPGR, 3D-IR-SPGR-SS,    |            |
# |                   | 3D-IR-SS, 3D-PR-SPGR, 3D-PR-SPGR-SS, 3D-PR-SS, 3D-SE-EPI,       |            |
# |                   | 3D-SPGR, 3D-SPGR-SS, 3D-SR-SPGR, 3D-SR-SPGR-SS, 3D-SR-SS,       |            |
# |                   | ZTE-3D-IR-SPGR-SS, ZTE-3D-SPGR-SS                               |            |
# | tof_corr          | False, True                                                     | False      |
# | magnitude         | False, True                                                     | True       |
# | trigger           | False, True                                                     | False      |
# | calibrate         | False, True                                                     | False      |
# | water_exchange    | F, N, R                                                         | F          |
# | baseline          | literature, measured                                            | literature |
# | bolus             | double, dual, single                                            | single     |
# | heartlung         | chain, comp, pfcomp                                             | pfcomp     |
# | organs            | 2cxm, comp                                                      | comp       |
# | liver             | 1I-EC, 1I-EC-HF, 1I-IC, 1I-IC-HF, 1I-IC-U                       | 1I-EC      |
# | non_stationary    | E, None, U, UE                                                  | None       |
# | t1_relaxation_ao  | None, lin                                                       | lin        |
# | t1_relaxation_pv  | None, lin                                                       | lin        |
# | t1_relaxation_li  | None, lin                                                       | lin        |
# | t2_relaxation_ao  | None, lin                                                       | None       |
# | t2_relaxation_pv  | None, lin                                                       | None       |
# | t2_relaxation_li  | None, lin                                                       | None       |
# | t2s_relaxation_ao | None, lin, quad                                                 | lin        |
# | t2s_relaxation_pv | None, lin, quad                                                 | lin        |
# | t2s_relaxation_li | None, lin, quad                                                 | lin        |
# +--------------------------------------------------------------------------------------------------+

# +----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                                  AortaPortalLiver - all inputs (n = 83)                                                                   |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | Key            | Unit       | Name                                                                            | Group           | Init       | Bounds        | DICOM | OSIPI     |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | BAT            | sec        | bolus arrival time                                                              | Indicator       | 30         | (-30, 30)     |       |           |
# | BAT_1          | sec        | 1st bolus arrival time                                                          | Indicator       | 30         | (-30, 30)     |       |           |
# | BAT_2          | sec        | 2nd bolus arrival time                                                          | Indicator       | 30         | (-30, 30)     |       |           |
# | agent          |            | contrast agent generic name                                                     | Indicator       | gadoterate |               |       |           |
# | dose           | mL/kg      | contrast agent dose                                                             | Indicator       | 0.1        | (0, 0.2)      |       |           |
# | dose_1         | mL/kg      | 1st contrast agent dose                                                         | Indicator       | 0.1        | (0, 0.2)      |       |           |
# | dose_2         | mL/kg      | 2nd contrast agent dose                                                         | Indicator       | 0.1        | (0, 0.2)      |       |           |
# | rate           | mL/s       | injection rate                                                                  | Indicator       | 1          | (0, 10)       |       |           |
# | rate_1         | mL/s       | 1st injection rate                                                              | Indicator       | 1          | (0, 10)       |       |           |
# | rate_2         | mL/s       | 2nd injection rate                                                              | Indicator       | 1          | (0, 10)       |       |           |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | NSR_ao         |            | noise-to-signal ratio in the aorta                                              | Signal          | 0.0        | (0, 100000.0) |       |           |
# | NSR_li         |            | noise-to-signal ratio in the liver                                              | Signal          | 0.0        | (0, 100000.0) |       |           |
# | NSR_pv         |            | noise-to-signal ratio in the portal vein                                        | Signal          | 0.0        | (0, 100000.0) |       |           |
# | S0_ao          | a.u.       | signal scaling factor in the aorta                                              | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | S0_li          | a.u.       | signal scaling factor in the liver                                              | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | S0_pv          | a.u.       | signal scaling factor in the portal vein                                        | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | Scal_ao        | a.u.       | calibration signal in the aorta                                                 | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | Scal_li        | a.u.       | calibration signal in the liver                                                 | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | Scal_pv        | a.u.       | calibration signal in the portal vein                                           | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | iScal_ao       |            | indices of calibration signal in the aorta                                      | Signal          | 0          |               |       |           |
# | iScal_li       |            | indices of calibration signal in the liver                                      | Signal          | 0          |               |       |           |
# | iScal_pv       |            | indices of calibration signal in the portal vein                                | Signal          | 0          |               |       |           |
# | iStrig_ao      |            | indices of the signal trigger in the aorta                                      | Signal          | None       |               |       |           |
# | iStrig_li      |            | indices of the signal trigger in the liver                                      | Signal          | None       |               |       |           |
# | iStrig_pv      |            | indices of the signal trigger in the portal vein                                | Signal          | None       |               |       |           |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | FA             | deg        | flip angle                                                                      | Sequence        | 15         | (0, 180)      |       |           |
# | Nk0            |            | number of acquired phase lines to the center of k-space                         | Sequence        | 64         | (0, 1000)     |       |           |
# | Nph            |            | number of acquired phase lines in k-space                                       | Sequence        | 128        | (0, 1000)     |       |           |
# | Nz             |            | number of slices in a multi-slice acquisition                                   | Sequence        | 64         | (0, 1000)     |       |           |
# | PA             | deg        | preparation Pulse Flip Angle                                                    | Sequence        | 90         | (0, 180)      |       |           |
# | SA             | deg        | saturation Slab Flip Angle                                                      | Sequence        | 0          | (0, 180)      |       |           |
# | TA             | sec        | acquisition time                                                                | Sequence        | 2.0        | (0, 30)       |       |           |
# | TD             | sec        | prepulse delay                                                                  | Sequence        | 0.05       | (0, 1)        |       |           |
# | TE             | sec        | echo time                                                                       | Sequence        | 0.001      | (0, 10)       |       |           |
# | TE1            | sec        | first echo time in a multi-echo sequence                                        | Sequence        | 0.001      | (0, 1)        |       |           |
# | TE2            | sec        | second echo time in a multi-echo sequence                                       | Sequence        | 0.005      | (0, 1)        |       |           |
# | TP             | sec        | preparation delay                                                               | Sequence        | 0.05       | (0, 1)        |       |           |
# | TR             | sec        | repetition time                                                                 | Sequence        | 0.005      | (0, 1)        |       |           |
# | field_strength | T          | magnetic field strength                                                         | Sequence        | 3          | (0, 20)       |       |           |
# | iz             |            | slice number in a multi-slice acquisition                                       | Sequence        | 0          | (0, 1000)     |       |           |
# | tacq           | sec        | acquisition duration                                                            | Sequence        | 240        | (0, 10000.0)  |       |           |
# | tstart         | sec        | start of the acquisition                                                        | Sequence        | 0          | (0, 10000.0)  |       |           |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | B1corr_ao      |            | B1-correction factor in the aorta                                               | Electromagnetic | 1          | (0, 5)        |       |           |
# | B1corr_li      |            | B1-correction factor in the liver                                               | Electromagnetic | 1          | (0, 5)        |       |           |
# | B1corr_pv      |            | B1-correction factor in the portal vein                                         | Electromagnetic | 1          | (0, 5)        |       |           |
# | R1_b           | Hz         | tissue R1 in the blood                                                          | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_e           | Hz         | tissue R1 in extracellular space                                                | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_h           | Hz         | tissue R1 in hepatocytes                                                        | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | me             | A cm2/mL   | equilibrium magnetization                                                       | Electromagnetic | 1          | (0, 5)        |       |           |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | CO             | mL/sec     | cardiac output                                                                  | Physiological   | 100        | (0, 500)      |       |           |
# | D_hl           |            | transit time dispersion in the heart and Lungs                                  | Physiological   | 0.2        | (0.01, 0.99)  |       |           |
# | E_li           |            | extraction fraction in the liver                                                | Physiological   | 0.1        | (0.0, 1.0)    |       |           |
# | E_or           |            | extraction fraction in the organs                                               | Physiological   | 0.15       | (0, 0.5)      |       |           |
# | Ef_li          |            | final extraction fraction in the liver                                          | Physiological   | 0.1        | (0.0, 1.0)    |       |           |
# | Ei_li          |            | initial extraction fraction in the liver                                        | Physiological   | 0.1        | (0.0, 1.0)    |       |           |
# | GFR            | mL/sec     | glomerular filtration rate                                                      | Physiological   | 2          | (0, 10)       |       |           |
# | H              |            | hematocrit                                                                      | Physiological   | 0.45       | (0, 1)        |       |           |
# | PSw_e2h        | mL/sec/cm3 | water permeability-surface area product from extracellular space to hepatocytes | Physiological   | 0.03       | (0, 100)      |       |           |
# | PSw_h2e        | mL/sec/cm3 | water permeability-surface area product from hepatocytes to extracellular space | Physiological   | 0.03       | (0, 100)      |       |           |
# | TF             | sec        | inflow time                                                                     | Physiological   | 0.5        | (0, 10)       |       |           |
# | T_b_or         | sec        | mean transit time in blood of the organs                                        | Physiological   | 20         | (0, 60)       |       |           |
# | T_e_or         | sec        | mean transit time in extracellular space of the organs                          | Physiological   | 120        | (0, 800)      |       |           |
# | T_gu           | sec        | mean transit time in the gut                                                    | Physiological   | 30         | (0.1, 60)     |       |           |
# | T_h            | sec        | mean transit time in hepatocytes                                                | Physiological   | 1800       | (600, 36000)  |       |           |
# | T_hl           | sec        | mean transit time in the heart and Lungs                                        | Physiological   | 10         | (0, 30)       |       |           |
# | T_la           | sec        | mean transit time in the liver artery                                           | Physiological   | 30         | (0.1, 60)     |       |           |
# | Tf_h           | sec        | final mean transit time in hepatocytes                                          | Physiological   | 1800       | (600, 36000)  |       |           |
# | Ti_h           | sec        | initial mean transit time in hepatocytes                                        | Physiological   | 1800       | (600, 36000)  |       |           |
# | fCO_li         |            | fraction of the cardiac output in the liver                                     | Physiological   | 0.1        | (0, 0.5)      |       |           |
# | ffa            |            | arterial flow fraction                                                          | Physiological   | 0.2        | (0, 1)        |       |           |
# | k_e2h          | mL/sec/cm3 | tissue transfer rate from extracellular space to hepatocytes                    | Physiological   | 0.003      | (0.0, 0.1)    |       |           |
# | kf_e2h         | mL/sec/cm3 | final tissue transfer rate from extracellular space to hepatocytes              | Physiological   | 0.003      | (0.0, 0.1)    |       |           |
# | ki_e2h         | mL/sec/cm3 | initial tissue transfer rate from extracellular space to hepatocytes            | Physiological   | 0.003      | (0.0, 0.1)    |       |           |
# | v_e_li         | mL/cm3     | volume fraction in extracellular space of the liver                             | Physiological   | 0.3        | (0.01, 0.6)   |       |           |
# | v_h            | mL/cm3     | volume fraction in hepatocytes                                                  | Physiological   | 1          | (0, 1)        |       |           |
# | v_li           | mL/cm3     | volume fraction in the liver                                                    | Physiological   | 1          | (0, 1)        |       |           |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | dose_tolerance |            | dose tolerance                                                                  | Hyperparameters | 0.1        |               |       |           |
# | dt             | sec        | pseudo-continuous time step                                                     | Hyperparameters | 0.5        |               |       |           |
# +----------------+------------+---------------------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | vol_ao         | cm3        | ROI volume in the aorta                                                         | Whole-body      | 10         | (0.0, 1000)   |       |           |
# | vol_la         | cm3        | ROI volume in the liver artery                                                  | Whole-body      | 150        | (0.0, 1000)   |       |           |
# | vol_li         | cm3        | ROI volume in the liver                                                         | Whole-body      | 1000       | (0, 10000)    |       |           |
# | vol_pv         | cm3        | ROI volume in the portal vein                                                   | Whole-body      | 150        | (0.0, 1000)   |       |           |
# | weight         | kg         | body weight                                                                     | Whole-body      | 70         | (0, 300)      |       |           |
# +----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+

# +----------------------------------------------------------------------------------------------------------------------------+
# |                                       AortaPortalLiver - all outputs (n = 46)                                       |
# +--------+----------+------------------------------------------------+-----------------+-------+---------+-------+-----------+
# | Key    | Unit     | Name                                           | Group           | Init  | Bounds  | DICOM | OSIPI     |
# +--------+----------+------------------------------------------------+-----------------+-------+---------+-------+-----------+
# | C_ao   | mmol/cm3 | tissue concentration in the aorta              | Indicator       | 0.005 | (0, 1)  |       |           |
# | C_la   | mmol/cm3 | tissue concentration in the liver artery       | Indicator       | 0.005 | (0, 1)  |       |           |
# | C_li   | mmol/cm3 | tissue concentration in the liver              | Indicator       | 0.005 | (0, 1)  |       |           |
# | C_pv   | mmol/cm3 | tissue concentration in the portal vein        | Indicator       | 0.005 | (0, 1)  |       |           |
# | J_ao   | mmol/sec | indicator flux in the aorta                    | Indicator       | 1     | (0, 10) |       |           |
# | J_la   | mmol/sec | indicator flux in the liver artery             | Indicator       | 1     | (0, 10) |       |           |
# | J_lag  | mmol/sec | indicator flux in the liver artery and gut     | Indicator       | 1     | (0, 10) |       |           |
# | J_li   | mmol/sec | indicator flux in the liver                    | Indicator       | 1     | (0, 10) |       |           |
# | J_or   | mmol/sec | indicator flux in the organs                   | Indicator       | 1     | (0, 10) |       |           |
# | J_pv   | mmol/sec | indicator flux in the portal vein              | Indicator       | 1     | (0, 10) |       |           |
# | J_ve   | mmol/sec | indicator flux in the vein                     | Indicator       | 1     | (0, 10) |       |           |
# | ci_ao  | mmol/mL  | inlet concentration in the aorta               | Indicator       | 0.005 |         |       |           |
# | ci_la  | mmol/mL  | inlet concentration in the liver artery        | Indicator       | 0.005 |         |       |           |
# | ci_li  | mmol/mL  | inlet concentration in the liver               | Indicator       | 0.005 |         |       |           |
# | ci_pv  | mmol/mL  | inlet concentration in the portal vein         | Indicator       | 0.005 |         |       |           |
# | tC     | sec      | concentration time points                      | Indicator       | 0.0   |         |       |           |
# +--------+----------+------------------------------------------------+-----------------+-------+---------+-------+-----------+
# | S0_ao  | a.u.     | signal scaling factor in the aorta             | Signal          | 1.0   | (0, 5)  |       | Q.MS1.010 |
# | S0_li  | a.u.     | signal scaling factor in the liver             | Signal          | 1.0   | (0, 5)  |       | Q.MS1.010 |
# | S0_pv  | a.u.     | signal scaling factor in the portal vein       | Signal          | 1.0   | (0, 5)  |       | Q.MS1.010 |
# | S_ao   | a.u.     | signal in the aorta                            | Signal          | 1.0   | (0, 5)  |       |           |
# | S_li   | a.u.     | signal in the liver                            | Signal          | 1.0   | (0, 5)  |       |           |
# | S_pv   | a.u.     | signal in the portal vein                      | Signal          | 1.0   | (0, 5)  |       |           |
# | tS_ao  | sec      | signal time points in the aorta                | Signal          | 0.0   |         |       |           |
# | tS_li  | sec      | signal time points in the liver                | Signal          | 0.0   |         |       |           |
# | tS_pv  | sec      | signal time points in the portal vein          | Signal          | 0.0   |         |       |           |
# +--------+----------+------------------------------------------------+-----------------+-------+---------+-------+-----------+
# | M_ao   | A/cm     | magnetization in the aorta                     | Electromagnetic | 1     | (0, 5)  |       |           |
# | M_li   | A/cm     | magnetization in the liver                     | Electromagnetic | 1     | (0, 5)  |       |           |
# | M_pv   | A/cm     | magnetization in the portal vein               | Electromagnetic | 1     | (0, 5)  |       |           |
# | R1_ao  | Hz       | tissue R1 in the aorta                         | Electromagnetic | 0.65  | (0, 5)  |       |           |
# | R1_li  | Hz       | tissue R1 in the liver                         | Electromagnetic | 0.65  | (0, 5)  |       |           |
# | R1_pv  | Hz       | tissue R1 in the portal vein                   | Electromagnetic | 0.65  | (0, 5)  |       |           |
# | R1i_ao | Hz       | inlet R1 in the aorta                          | Electromagnetic | 0.65  | (0, 5)  |       |           |
# | R1i_li | Hz       | inlet R1 in the liver                          | Electromagnetic | 0.65  | (0, 5)  |       |           |
# | R1i_pv | Hz       | inlet R1 in the portal vein                    | Electromagnetic | 0.65  | (0, 5)  |       |           |
# | R2_ao  | Hz       | tissue R2 in the aorta                         | Electromagnetic | 2.0   | (0, 5)  |       |           |
# | R2_li  | Hz       | tissue R2 in the liver                         | Electromagnetic | 2.0   | (0, 5)  |       |           |
# | R2_pv  | Hz       | tissue R2 in the portal vein                   | Electromagnetic | 2.0   | (0, 5)  |       |           |
# | R2s_ao | Hz       | tissue R2* in the aorta                        | Electromagnetic | 20    | (0, 5)  |       |           |
# | R2s_li | Hz       | tissue R2* in the liver                        | Electromagnetic | 20    | (0, 5)  |       |           |
# | R2s_pv | Hz       | tissue R2* in the portal vein                  | Electromagnetic | 20    | (0, 5)  |       |           |
# | tM_ao  | sec      | magnetization time points in the aorta         | Electromagnetic | 0.0   |         |       |           |
# | tM_li  | sec      | magnetization time points in the liver         | Electromagnetic | 0.0   |         |       |           |
# | tM_pv  | sec      | magnetization time points in the portal vein   | Electromagnetic | 0.0   |         |       |           |
# | tR_ao  | sec      | relaxation rate time points in the aorta       | Electromagnetic | 0.0   |         |       |           |
# | tR_li  | sec      | relaxation rate time points in the liver       | Electromagnetic | 0.0   |         |       |           |
# | tR_pv  | sec      | relaxation rate time points in the portal vein | Electromagnetic | 0.0   |         |       |           |
# +----------------------------------------------------------------------------------------------------------------------------+

from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.module import Module
from dcmri.core.quantity import Qty, quantity_data
from dcmri.core.sequences import sequence_channels

from dcmri.modules_tissues.modules_liver import WaterExchangeLiver, RelaxivityLiver
from dcmri.modules_tissues.modules_artery import WaterExchangeArtery, RelaxivityArtery

from dcmri.modules_kinetics_conc import ConcAortaPortalLiver
from dcmri.modules_signal import ConcToSignal

rois = ['ao', 'pv', 'li']

options = deepcopy(
    ConcToSignal._options | 
    WaterExchangeArtery._options | 
    WaterExchangeLiver._options | 
    RelaxivityArtery._options | 
    RelaxivityLiver._options | 
    ConcAortaPortalLiver._options
)
default_state = deepcopy(
    ConcToSignal._default_state | 
    WaterExchangeArtery._default_state | 
    WaterExchangeLiver._default_state | 
    RelaxivityArtery._default_state | 
    RelaxivityLiver._default_state | 
    ConcAortaPortalLiver._default_state
)
smap = {roi: {} for roi in rois}

# ROI-specific configurations
roi_states = ['t1_relaxation', 't2_relaxation', 't2s_relaxation']
for key in roi_states:
    config = options.pop(key)
    default = default_state.pop(key)
    for roi in rois:
        options[f'{key}_{roi}'] = config
        default_state[f'{key}_{roi}'] = default
        smap[roi] |= {key: f'{key}_{roi}'}

options['inflow'].discard('inlet')
        

class AortaPortalLiver(Module):
    """Whole-body model for the aorta, portal vein and liver signal."""
    _options = options
    _default_state = default_state

    def _init(self):
        self._conc = ConcAortaPortalLiver()
        self._tissue_rel = {
            'ao': RelaxivityArtery(), 
            'pv': RelaxivityArtery(), 
            'li': RelaxivityLiver()}
        self._tissue_wex = {
            'ao': WaterExchangeArtery(), 
            'pv': WaterExchangeArtery(), 
            'li': WaterExchangeLiver()}
        self._conc_to_signal = {
            'ao': ConcToSignal(), 
            'pv': ConcToSignal(), 
            'li': ConcToSignal()}

    def _set(self, state:dict=None):
        # Only aorta has tof_corr
        roi_state = {
            'ao': state,
            'pv': state | {'tof_corr': False},
            'li': state | {'tof_corr': False}
        }
        roi_vars = {'C', 'ci', 'NSR', 'S0', 'Scal', 'iScal', 'iStrig', 'B1corr', 'S', 'M', 'R1', 'R1i', 'R2', 'R2s', 'tM', 'tS'}

        self._conc.set(state)
        for roi in rois:
            self._tissue_rel[roi].set(roi_state[roi])
            self._tissue_wex[roi].set(roi_state[roi])
            self._conc_to_signal[roi].set(roi_state[roi]) 

            iomap_roi = {'F_b_ar': f'F_b_{roi}'}
            iomap_roi |= {k: Qty(k, roi=roi).key for k in self._tissue_rel[roi]._outputs()}
            iomap_roi |= {k: Qty(k, roi=roi).key for k in self._tissue_wex[roi]._outputs()}
            iomap_roi |= {k: Qty(k, roi=roi).key for k in roi_vars}

            mapping = {'imap': iomap_roi, 'omap': iomap_roi, 'smap': smap[roi]}
            self._tissue_rel[roi].map(**mapping)
            self._tissue_wex[roi].map(**mapping)
            self._conc_to_signal[roi].map(**mapping)

    def _run(self, p: dict=None) -> dict:
        p['tmax'] = p['tstart'] + p['tacq'] + p['dt']
        p |= self._conc.run(p)
        for roi in rois:
            p |= self._tissue_rel[roi].run(p) 
            p |= self._tissue_wex[roi].run(p) 
            p |= self._conc_to_signal[roi].run(p)
        return p

    def _inputs(self) -> set:
        inputs = self._conc.inputs
        for roi in rois:
            inputs |= self._tissue_rel[roi].inputs 
            inputs |= self._tissue_wex[roi].inputs 
            inputs |= self._conc_to_signal[roi].inputs

        inputs -= {'tmax'} 
        inputs -= (self._conc.outputs - self._conc.inputs)
        for roi in rois:
            inputs -= (self._tissue_rel[roi].outputs - self._tissue_rel[roi].inputs)
            inputs -= (self._tissue_wex[roi].outputs - self._tissue_wex[roi].inputs)
        return inputs 
    
    def _outputs(self) -> set:
        outputs = self._conc.outputs
        for roi in rois:
            outputs |= self._conc_to_signal[roi].outputs 
            outputs -= {f'F_b_{roi}'}
        outputs -= {'F_b_la'}
        return outputs

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, data: dict=None): 
        p = self._default_data()
        p |= self._conc._dummy_data()

        n_channels = sequence_channels(self._state['sequence'])
        components = 1 if self._state['magnitude'] else 2
        n0 = 1
        Scal = np.zeros((n_channels, components, n0))
        Scal[:, 0, :] = 1

        for roi in rois:
            p |= {
                f'iScal_{roi}': np.arange(n0, dtype=int),
                f'Scal_{roi}': Scal, 
                'BAT_2': 90, # default is the same as BAT_1
            }
        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, fname:str=None, show=True):
        plt.plot(results['tS_ao'], results['S_ao'][0, 0, :], 'ro')
        plt.plot(results['tS_pv'], results['S_pv'][0, 0, :], 'gx')
        plt.plot(results['tS_li'], results['S_li'][0, 0, :], 'bx')

        if fname: 
            plt.savefig(fname)
        if show: 
            plt.show()
        else: 
            plt.close() 