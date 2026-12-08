# +--------------------------------------------------------------------------------------------------+
# |                               CortMed - all options (n = 10)                                |
# +----------------+--------------------------------------------------------------------+------------+
# | Key            | Values                                                             | Default    |
# +----------------+--------------------------------------------------------------------+------------+
# | t1_relaxation  | None, lin                                                          | lin        |
# | t2_relaxation  | None, lin                                                          | None       |
# | t2s_relaxation | None, lin, quad                                                    | lin        |
# | sequence       | 2D-DE-EPI, 2D-GE-EPI, 2D-SE-EPI, 2D-SPGR, 2D-SPGR-SS, 2D-SR-SPGR,  | 3D-SPGR-SS |
# |                | 3D-DE-EPI, 3D-GE-EPI, 3D-IR-SPGR, 3D-IR-SPGR-SS, 3D-IR-SS,         |            |
# |                | 3D-PR-SPGR, 3D-PR-SPGR-SS, 3D-PR-SS, 3D-SE-EPI, 3D-SPGR,           |            |
# |                | 3D-SPGR-SS, 3D-SR-SPGR, 3D-SR-SPGR-SS, 3D-SR-SS,                   |            |
# |                | ZTE-3D-IR-SPGR-SS, ZTE-3D-SPGR-SS                                  |            |
# | magnitude      | False, True                                                        | True       |
# | trigger        | False, True                                                        | False      |
# | calibrate      | False, True                                                        | False      |
# | water_exchange | F, N, R                                                            | F          |
# | baseline       | literature, measured                                               | literature |
# | kinetics       | 7C                                                                 | 7C         |
# +--------------------------------------------------------------------------------------------------+

# +----------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                            CortMed - all inputs (n = 55)                                                            |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | Key            | Unit       | Name                                                    | Group           | Init       | Bounds        | DICOM | OSIPI     |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | agent          |            | contrast agent generic name                             | Indicator       | gadoterate |               |       |           |
# | c_ar           | mmol/mL    | concentration in the artery                             | Indicator       | 0.005      | (0, 1)        |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | NSR_kc         |            | noise-to-signal ratio in the kidney cortex              | Signal          | 0.0        | (0, 100000.0) |       |           |
# | NSR_km         |            | noise-to-signal ratio in the kidney medulla             | Signal          | 0.0        | (0, 100000.0) |       |           |
# | S0_kc          | a.u.       | signal scaling factor in the kidney cortex              | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | S0_km          | a.u.       | signal scaling factor in the kidney medulla             | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | Scal_kc        | a.u.       | calibration signal in the kidney cortex                 | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | Scal_km        | a.u.       | calibration signal in the kidney medulla                | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | iScal_kc       |            | indices of calibration signal in the kidney cortex      | Signal          | 0          |               |       |           |
# | iScal_km       |            | indices of calibration signal in the kidney medulla     | Signal          | 0          |               |       |           |
# | iStrig_kc      |            | indices of the signal trigger in the kidney cortex      | Signal          | None       |               |       |           |
# | iStrig_km      |            | indices of the signal trigger in the kidney medulla     | Signal          | None       |               |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | FA             | deg        | flip angle                                              | Sequence        | 15         | (0, 180)      |       |           |
# | Nk0            |            | number of acquired phase lines to the center of k-space | Sequence        | 64         | (0, 1000)     |       |           |
# | Nph            |            | number of acquired phase lines in k-space               | Sequence        | 128        | (0, 1000)     |       |           |
# | Nz             |            | number of slices in a multi-slice acquisition           | Sequence        | 64         | (0, 1000)     |       |           |
# | PA             | deg        | preparation Pulse Flip Angle                            | Sequence        | 90         | (0, 180)      |       |           |
# | TA             | sec        | acquisition time                                        | Sequence        | 2.0        | (0, 30)       |       |           |
# | TD             | sec        | prepulse delay                                          | Sequence        | 0.05       | (0, 1)        |       |           |
# | TE             | sec        | echo time                                               | Sequence        | 0.001      | (0, 10)       |       |           |
# | TE1            | sec        | first echo time in a multi-echo sequence                | Sequence        | 0.001      | (0, 1)        |       |           |
# | TE2            | sec        | second echo time in a multi-echo sequence               | Sequence        | 0.005      | (0, 1)        |       |           |
# | TP             | sec        | preparation delay                                       | Sequence        | 0.05       | (0, 1)        |       |           |
# | TR             | sec        | repetition time                                         | Sequence        | 0.005      | (0, 1)        |       |           |
# | field_strength | T          | magnetic field strength                                 | Sequence        | 3          | (0, 20)       |       |           |
# | iz             |            | slice number in a multi-slice acquisition               | Sequence        | 0          | (0, 1000)     |       |           |
# | tstart         | sec        | start of the acquisition                                | Sequence        | 0          | (0, 10000.0)  |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | B1corr_kc      |            | B1-correction factor in the kidney cortex               | Electromagnetic | 1          | (0, 5)        |       |           |
# | B1corr_km      |            | B1-correction factor in the kidney medulla              | Electromagnetic | 1          | (0, 5)        |       |           |
# | R1_cd          | Hz         | tissue R1 in collecting ducts                           | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_dt          | Hz         | tissue R1 in distal tubuli                              | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_gc          | Hz         | tissue R1 in glomerular capillaries                     | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_lh          | Hz         | tissue R1 in lis-of-Henle                               | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_pt          | Hz         | tissue R1 in proximal tubuli                            | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_vb          | Hz         | tissue R1 in the venous blood                           | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | me             | A cm2/mL   | equilibrium magnetization                               | Electromagnetic | 1          | (0, 5)        |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | E_ki           |            | extraction fraction in the kidney                       | Physiological   | 0.15       | (0, 1)        |       |           |
# | F_p_ki         | mL/sec/cm3 | flow per unit tissue in plasma of the kidney            | Physiological   | 0.02       | (0, 1)        |       |           |
# | H              |            | hematocrit                                              | Physiological   | 0.45       | (0, 1)        |       |           |
# | PSw            | mL/sec/cm3 | water permeability-surface area product                 | Physiological   | 0.03       | (0, 100)      |       |           |
# | T_ar           | sec        | mean transit time in the artery                         | Physiological   | 30         | (0.1, 60)     |       |           |
# | T_cd           | sec        | mean transit time in collecting ducts                   | Physiological   | 30         | (0, 180)      |       |           |
# | T_dt           | sec        | mean transit time in distal tubuli                      | Physiological   | 30         | (0, 180)      |       |           |
# | T_gc           | sec        | mean transit time in glomerular capillaries             | Physiological   | 4          | (0, 30)       |       |           |
# | T_lh           | sec        | mean transit time in lis-of-Henle                       | Physiological   | 60         | (0, 180)      |       |           |
# | T_pcv          | sec        | mean transit time in peritubular capillaries and veins  | Physiological   | 10         | (0, 30)       |       |           |
# | T_pt           | sec        | mean transit time in proximal tubuli                    | Physiological   | 60         | (0, 180)      |       |           |
# | ffc            |            | cortical flow fraction                                  | Physiological   | 0.8        | (0, 1)        |       |           |
# | v_cd           | mL/cm3     | volume fraction in collecting ducts                     | Physiological   | 1          | (0, 1)        |       |           |
# | v_dt           | mL/cm3     | volume fraction in distal tubuli                        | Physiological   | 1          | (0, 1)        |       |           |
# | v_gc           | mL/cm3     | volume fraction in glomerular capillaries               | Physiological   | 1          | (0, 1)        |       |           |
# | v_lh           | mL/cm3     | volume fraction in lis-of-Henle                         | Physiological   | 1          | (0, 1)        |       |           |
# | v_pt           | mL/cm3     | volume fraction in proximal tubuli                      | Physiological   | 1          | (0, 1)        |       |           |
# | v_vb           | mL/cm3     | volume fraction in the venous blood                     | Physiological   | 1          | (0, 1)        |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | dt             | sec        | pseudo-continuous time step                             | Hyperparameters | 0.5        |               |       |           |
# +----------------------------------------------------------------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------------------------------+
# |                                                   CortMed - all outputs (n = 26)                                                   |
# +--------+----------+--------------------------------------------------------------+-----------------+-------+--------+-------+-----------+
# | Key    | Unit     | Name                                                         | Group           | Init  | Bounds | DICOM | OSIPI     |
# +--------+----------+--------------------------------------------------------------+-----------------+-------+--------+-------+-----------+
# | C_kc   | mmol/cm3 | tissue concentration in the kidney cortex                    | Indicator       | 0.005 | (0, 1) |       |           |
# | C_km   | mmol/cm3 | tissue concentration in the kidney medulla                   | Indicator       | 0.005 | (0, 1) |       |           |
# | ci_ki  | mmol/mL  | inlet concentration in the kidney                            | Indicator       | 0.005 |        |       |           |
# | tC     | sec      | concentration time points                                    | Indicator       | 0.0   |        |       |           |
# +--------+----------+--------------------------------------------------------------+-----------------+-------+--------+-------+-----------+
# | S0_kc  | a.u.     | signal scaling factor in the kidney cortex                   | Signal          | 1.0   | (0, 5) |       | Q.MS1.010 |
# | S0_km  | a.u.     | signal scaling factor in the kidney medulla                  | Signal          | 1.0   | (0, 5) |       | Q.MS1.010 |
# | S_kc   | a.u.     | signal in the kidney cortex                                  | Signal          | 1.0   | (0, 5) |       |           |
# | S_km   | a.u.     | signal in the kidney medulla                                 | Signal          | 1.0   | (0, 5) |       |           |
# | tS_kc  | sec      | signal time points in the kidney cortex                      | Signal          | 0.0   |        |       |           |
# | tS_km  | sec      | signal time points in the kidney medulla                     | Signal          | 0.0   |        |       |           |
# +--------+----------+--------------------------------------------------------------+-----------------+-------+--------+-------+-----------+
# | M_kc   | A/cm     | magnetization in the kidney cortex                           | Electromagnetic | 1     | (0, 5) |       |           |
# | M_km   | A/cm     | magnetization in the kidney medulla                          | Electromagnetic | 1     | (0, 5) |       |           |
# | Mz_kc  | A/cm     | longitudinal magnetization in the kidney cortex              | Electromagnetic | 1     | (0, 5) |       |           |
# | Mz_km  | A/cm     | longitudinal magnetization in the kidney medulla             | Electromagnetic | 1     | (0, 5) |       |           |
# | R1_kc  | Hz       | tissue R1 in the kidney cortex                               | Electromagnetic | 0.65  | (0, 5) |       |           |
# | R1_km  | Hz       | tissue R1 in the kidney medulla                              | Electromagnetic | 0.65  | (0, 5) |       |           |
# | R1i_kc | Hz       | inlet R1 in the kidney cortex                                | Electromagnetic | 0.65  | (0, 5) |       |           |
# | R2_kc  | Hz       | tissue R2 in the kidney cortex                               | Electromagnetic | 2.0   | (0, 5) |       |           |
# | R2_km  | Hz       | tissue R2 in the kidney medulla                              | Electromagnetic | 2.0   | (0, 5) |       |           |
# | R2s_kc | Hz       | tissue R2* in the kidney cortex                              | Electromagnetic | 20    | (0, 5) |       |           |
# | R2s_km | Hz       | tissue R2* in the kidney medulla                             | Electromagnetic | 20    | (0, 5) |       |           |
# | tM_kc  | sec      | magnetization time points in the kidney cortex               | Electromagnetic | 0.0   |        |       |           |
# | tM_km  | sec      | magnetization time points in the kidney medulla              | Electromagnetic | 0.0   |        |       |           |
# | tMz_kc | sec      | longitudinal magnetization time points in the kidney cortex  | Electromagnetic | 0.0   |        |       |           |
# | tMz_km | sec      | longitudinal magnetization time points in the kidney medulla | Electromagnetic | 0.0   |        |       |           |
# | tR     | sec      | relaxation rate time points                                  | Electromagnetic | 0.0   |        |       |           |
# +-----------------------------------------------------------------------------------------------------------------------------------------+
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.quantity import Qty, quantity_data
from dcmri.core.sequences import sequence_channels
from dcmri.core.module import Module
from dcmri.modules_tissues.modules_generic import RelaxivityGeneric, WaterExchangeGeneric
from dcmri.modules_kinetics_conc import ConcCortMed
from dcmri.modules_signal import ConcToSignal

rois = ['kc', 'km']

options = deepcopy(
    ConcToSignal._options | 
    WaterExchangeGeneric._options | 
    RelaxivityGeneric._options | 
    ConcCortMed._options)
default_state = deepcopy(
    ConcToSignal._default_state | 
    WaterExchangeGeneric._default_state | 
    RelaxivityGeneric._default_state | 
    ConcCortMed._default_state)

for k in ('tof_corr', 'inflow'):
    options.pop(k, None)
    default_state.pop(k, None)


class CortMed(Module):
    """Whole-body model for the aorta and liver signal."""
    _options = options
    _default_state = default_state

    def _init(self):
        self._conc = ConcCortMed()
        self._tissue_rel = {roi: RelaxivityGeneric() for roi in rois}
        self._tissue_wex = {roi: WaterExchangeGeneric() for roi in rois}
        self._conc_to_signal = {roi: ConcToSignal() for roi in rois}

    def _set(self, state:dict=None):
        self._conc.set(state)
        state = {
            'kc': state | {'inflow': 'pool'}, 
            'km': state | {'inflow': 'inlet'} # Medulla recieves inflow from the cortex outlet
        }
        for roi in ['kc', 'km']:
            self._tissue_rel[roi].set(state[roi])
            self._tissue_wex[roi].set(state[roi])
            self._conc_to_signal[roi].set(state[roi])

            imap = {k: Qty(k, roi=roi).key for k in {'C', 'NSR', 'S0', 'Scal', 'iScal', 'iStrig', 'B1corr'}}
            imap |= {'ci':'ci_ki'}
            omap = {k: Qty(k, roi=roi).key for k in self._conc_to_signal[roi]._outputs() - {'tR'}}
            self._conc_to_signal[roi].map(imap=imap, omap=omap)

    def _inputs(self) -> set:
        comps = ['gc', 'vb', 'pt', 'dt', 'lh', 'cd']

        inputs = {f'v_{c}' for c in comps}
        inputs |= {f'R1_{c}' for c in comps}
        inputs |= {'F_p_ki', 'H', 'ffc', 'E_ki'}
        inputs |= self._conc.inputs
        for roi in ['kc', 'km']:
            inputs |= self._tissue_rel[roi].inputs 
            inputs |= self._tissue_wex[roi].inputs 
            inputs |= self._conc_to_signal[roi].inputs

        inputs -= {'tacq', 'v_t', 'R1_t', 'F_b', 'Mzi', 'tMi'} # remove derived
        inputs -= (self._conc.outputs - self._conc.inputs)
        for roi in ['kc', 'km']:
            inputs -= (self._tissue_rel[roi].outputs - self._tissue_rel[roi].inputs)
            inputs -= (self._tissue_wex[roi].outputs - self._tissue_wex[roi].inputs)
        return inputs 
    
    def _outputs(self) -> set:
        outputs = self._conc.outputs
        for roi in ['kc', 'km']:
            outputs |= self._conc_to_signal[roi].outputs 
        return outputs

    def _run(self, p: dict=None) -> dict:

        # Cortex and medulla concentration
        
        p |= self._conc.run(p)
        p['tacq'] = p['dt'] * (p['ci_ki'].size - 1)

        # Cortex signal

        roi = 'kc'

        p['v_t'] = [p[f'v_{c}'] for c in ['gc', 'vb', 'pt', 'dt']]
        p['R1_t'] = [p[f'R1_{c}'] for c in ['gc', 'vb', 'pt', 'dt']]

        p |= self._tissue_rel[roi].run(p) 

        p['F_b'] = p['F_p_ki'] / (1 - p['H'])

        p |= self._tissue_wex[roi].run(p) 
        p |= self._conc_to_signal[roi].run(p)

        # Medulla signal

        roi = 'km'

        p['v_t'] = [p[f'v_{c}'] for c in ['vb', 'lh', 'cd']]
        p['R1_t'] = [p[f'R1_{c}'] for c in ['vb', 'lh', 'cd']]

        p |= self._tissue_rel[roi].run(p)

        p['F_b'] = (p['F_p_ki'] / (1 - p['H'])) * (1 - p['ffc']) * (1 - p['E_ki']) 

        p |= self._tissue_wex[roi].run(p) 

        p['Mzi'] = p['M_kc'][0, 2, 0, :].reshape((1, -1)) # Cortex blood Mz is inlet for Medulla
        p['tMi'] = p['tM_kc']

        p |= self._conc_to_signal[roi].run(p)

        return p  

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, data:dict=None): 
        n0, nt = 1, 180

        p = self._default_data()
        n_channels = sequence_channels(self._state['sequence'])
        components = 1 if self._state['magnitude'] else 2
        
        Scal = np.zeros((n_channels, components, n0))
        Scal[:, 0, :] = 1

        for roi in ['kc', 'km']:
            p |= {
                f'iScal_{roi}': np.arange(n0, dtype=int),
                f'Scal_{roi}': Scal, 
            }
        p['c_ar'] = np.ones(nt)
        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, fname:str=None, show=True):
        plt.plot(results['tS_kc'], results['S_kc'][0, 0, :], 'ro')
        plt.plot(results['tS_km'], results['S_km'][0, 0, :], 'bo')

        if fname is not None: 
            plt.savefig(fname=fname)
        if show: 
            plt.show()
        else: 
            plt.close()