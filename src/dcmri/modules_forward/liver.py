 
# +--------------------------------------------------------------------------------------------------+
# |                               Liver - all options (n = 12)                                |
# +----------------+--------------------------------------------------------------------+------------+
# | Key            | Values                                                             | Default    |
# +----------------+--------------------------------------------------------------------+------------+
# | t1_relaxation  | None, lin                                                          | lin        |
# | t2_relaxation  | None, lin                                                          | None       |
# | t2s_relaxation | None, lin, quad                                                    | lin        |
# | inflow         | none, pool                                                         | none       |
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
# | kinetics       | 1I-EC, 1I-EC-HF, 1I-IC, 1I-IC-HF, 1I-IC-U, 2I-EC, 2I-EC-HF, 2I-IC, | 2I-EC      |
# |                | 2I-IC-HF, 2I-IC-U                                                  |            |
# | non_stationary | E, None, U, UE                                                     | None       |
# +--------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                                   Liver - all inputs (n = 43)                                                                  |
# +----------------+------------+----------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | Key            | Unit       | Name                                                                 | Group           | Init       | Bounds        | DICOM | OSIPI     |
# +----------------+------------+----------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | agent          |            | contrast agent generic name                                          | Indicator       | gadoterate |               |       |           |
# | ci_li          | mmol/mL    | inlet concentration in the liver                                     | Indicator       | 0.005      |               |       |           |
# +----------------+------------+----------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | NSR_li         |            | noise-to-signal ratio in the liver                                   | Signal          | 0.0        | (0, 100000.0) |       |           |
# | S0_li          | a.u.       | signal scaling factor in the liver                                   | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | Scal_li        | a.u.       | calibration signal in the liver                                      | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | iScal_li       |            | indices of calibration signal in the liver                           | Signal          | 0          |               |       |           |
# | iStrig_li      |            | indices of the signal trigger in the liver                           | Signal          | None       |               |       |           |
# +----------------+------------+----------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | FA             | deg        | flip angle                                                           | Sequence        | 15         | (0, 180)      |       |           |
# | Nk0            |            | number of acquired phase lines to the center of k-space              | Sequence        | 64         | (0, 1000)     |       |           |
# | Nph            |            | number of acquired phase lines in k-space                            | Sequence        | 128        | (0, 1000)     |       |           |
# | Nz             |            | number of slices in a multi-slice acquisition                        | Sequence        | 64         | (0, 1000)     |       |           |
# | PA             | deg        | preparation Pulse Flip Angle                                         | Sequence        | 90         | (0, 180)      |       |           |
# | TA             | sec        | acquisition time                                                     | Sequence        | 2.0        | (0, 30)       |       |           |
# | TD             | sec        | prepulse delay                                                       | Sequence        | 0.05       | (0, 1)        |       |           |
# | TE             | sec        | echo time                                                            | Sequence        | 0.001      | (0, 10)       |       |           |
# | TE1            | sec        | first echo time in a multi-echo sequence                             | Sequence        | 0.001      | (0, 1)        |       |           |
# | TE2            | sec        | second echo time in a multi-echo sequence                            | Sequence        | 0.005      | (0, 1)        |       |           |
# | TP             | sec        | preparation delay                                                    | Sequence        | 0.05       | (0, 1)        |       |           |
# | TR             | sec        | repetition time                                                      | Sequence        | 0.005      | (0, 1)        |       |           |
# | field_strength | T          | magnetic field strength                                              | Sequence        | 3          | (0, 20)       |       |           |
# | iz             |            | slice number in a multi-slice acquisition                            | Sequence        | 0          | (0, 1000)     |       |           |
# | tstart         | sec        | start of the acquisition                                             | Sequence        | 0          | (0, 10000.0)  |       |           |
# +----------------+------------+----------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | B1corr_li      |            | B1-correction factor in the liver                                    | Electromagnetic | 1          | (0, 5)        |       |           |
# | R1_e           | Hz         | tissue R1 in extracellular space                                     | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | R1_h           | Hz         | tissue R1 in hepatocytes                                             | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | me             | A cm2/mL   | equilibrium magnetization                                            | Electromagnetic | 1          | (0, 5)        |       |           |
# +----------------+------------+----------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | E_li           |            | extraction fraction in the liver                                     | Physiological   | 0.1        | (0.0, 1.0)    |       |           |
# | Ef_li          |            | final extraction fraction in the liver                               | Physiological   | 0.1        | (0.0, 1.0)    |       |           |
# | Ei_li          |            | initial extraction fraction in the liver                             | Physiological   | 0.1        | (0.0, 1.0)    |       |           |
# | F_b_li         | mL/sec/cm3 | flow per unit tissue in blood of the liver                           | Physiological   | 0.02       | (0, 1)        |       |           |
# | F_p_li         | mL/sec/cm3 | flow per unit tissue in plasma of the liver                          | Physiological   | 0.01       | (0, 0.05)     |       |           |
# | PSw            | mL/sec/cm3 | water permeability-surface area product                              | Physiological   | 0.03       | (0, 100)      |       |           |
# | T_h            | sec        | mean transit time in hepatocytes                                     | Physiological   | 1800       | (600, 36000)  |       |           |
# | Tf_h           | sec        | final mean transit time in hepatocytes                               | Physiological   | 1800       | (600, 36000)  |       |           |
# | Ti_h           | sec        | initial mean transit time in hepatocytes                             | Physiological   | 1800       | (600, 36000)  |       |           |
# | ffa            |            | arterial flow fraction                                               | Physiological   | 0.2        | (0, 1)        |       |           |
# | k_e2h          | mL/sec/cm3 | tissue transfer rate from extracellular space to hepatocytes         | Physiological   | 0.003      | (0.0, 0.1)    |       |           |
# | kf_e2h         | mL/sec/cm3 | final tissue transfer rate from extracellular space to hepatocytes   | Physiological   | 0.003      | (0.0, 0.1)    |       |           |
# | ki_e2h         | mL/sec/cm3 | initial tissue transfer rate from extracellular space to hepatocytes | Physiological   | 0.003      | (0.0, 0.1)    |       |           |
# | v_e_li         | mL/cm3     | volume fraction in extracellular space of the liver                  | Physiological   | 0.3        | (0.01, 0.6)   |       |           |
# | v_h            | mL/cm3     | volume fraction in hepatocytes                                       | Physiological   | 1          | (0, 1)        |       |           |
# | v_li           | mL/cm3     | volume fraction in the liver                                         | Physiological   | 1          | (0, 1)        |       |           |
# +----------------+------------+----------------------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | dt             | sec        | pseudo-continuous time step                                          | Hyperparameters | 0.5        |               |       |           |
# +-----------------------------------------------------------------------------------------------------------------------------------------------------------------------+

# +-------------------------------------------------------------------------------------------------------------------+
# |                                        Liver - all outputs (n = 13)                                        |
# +--------+----------+----------------------------------------+-----------------+-------+--------+-------+-----------+
# | Key    | Unit     | Name                                   | Group           | Init  | Bounds | DICOM | OSIPI     |
# +--------+----------+----------------------------------------+-----------------+-------+--------+-------+-----------+
# | C_li   | mmol/cm3 | tissue concentration in the liver      | Indicator       | 0.005 | (0, 1) |       |           |
# | ci_li  | mmol/mL  | inlet concentration in the liver       | Indicator       | 0.005 |        |       |           |
# | tC_li  | sec      | concentration time points in the liver | Indicator       | 0.0   |        |       |           |
# +--------+----------+----------------------------------------+-----------------+-------+--------+-------+-----------+
# | S0_li  | a.u.     | signal scaling factor in the liver     | Signal          | 1.0   | (0, 5) |       | Q.MS1.010 |
# | S_li   | a.u.     | signal in the liver                    | Signal          | 1.0   | (0, 5) |       |           |
# | tS_li  | sec      | signal time points in the liver        | Signal          | 0.0   |        |       |           |
# +--------+----------+----------------------------------------+-----------------+-------+--------+-------+-----------+
# | M_li   | A/cm     | magnetization in the liver             | Electromagnetic | 1     | (0, 5) |       |           |
# | R1_li  | Hz       | tissue R1 in the liver                 | Electromagnetic | 0.65  | (0, 5) |       |           |
# | R1i_li | Hz       | inlet R1 in the liver                  | Electromagnetic | 0.65  | (0, 5) |       |           |
# | R2_li  | Hz       | tissue R2 in the liver                 | Electromagnetic | 2.0   | (0, 5) |       |           |
# | R2s_li | Hz       | tissue R2* in the liver                | Electromagnetic | 20    | (0, 5) |       |           |
# | tM_li  | sec      | magnetization time points in the liver | Electromagnetic | 0.0   |        |       |           |
# | tR_li  | sec      | relaxation rate time points            | Electromagnetic | 0.0   |        |       |           |
# +-------------------------------------------------------------------------------------------------------------------+

from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.quantity import Qty, quantity_data
from dcmri.core.module import Module
from dcmri.core.sequences import sequence_channels
from dcmri.modules_tissues.modules_liver import RelaxivityLiver, WaterExchangeLiver
from dcmri.modules_kinetics_conc import ConcLiver
from dcmri.modules_signal import ConcToSignal



roi = 'li'

options = deepcopy(
    ConcToSignal._options | 
    WaterExchangeLiver._options |
    RelaxivityLiver._options | 
    ConcLiver._options)
options['inflow'].discard('inlet')
options.pop('tof_corr')

default_state = deepcopy(
    ConcToSignal._default_state |
    WaterExchangeLiver._default_state | 
    RelaxivityLiver._default_state | 
    ConcLiver._default_state)
default_state.pop('tof_corr')


class Liver(Module):
    """Whole-body model for the aorta and liver signal."""
    _options = options
    _default_state = default_state

    def _init(self):
        self._conc = ConcLiver()
        self._conc_to_signal = ConcToSignal()
        self._tissue_rel = RelaxivityLiver()
        self._tissue_wex = WaterExchangeLiver()

    def _set(self, state:dict=None):
        self._conc.set(state)
        self._conc_to_signal.set(state)
        self._tissue_rel.set(state)
        self._tissue_wex.set(state)

        self._conc.map(omap={'ci_li': 'ci_li_1i'})

        iomap_roi = {k: Qty(k, roi=roi).key for k in self._tissue_rel._outputs() | self._tissue_wex._outputs() | {'v_e'}}
        self._tissue_rel.map(imap=iomap_roi, omap=iomap_roi)
        self._tissue_wex.map(imap=iomap_roi, omap=iomap_roi)

        iomap_roi |= {'ci': 'ci_li_1i'}
        iomap_roi |= {k: Qty(k, roi=roi).key for k in {'tC', 'C', 'NSR', 'S0', 'Scal', 'iScal', 'iStrig', 'B1corr', 'S', 'M', 'R1', 'R1i', 'R2', 'R2s', 'tR', 'tM', 'tS'}}
        self._conc_to_signal.map(imap=iomap_roi, omap=iomap_roi)

    def _inputs(self) -> set:
        inputs = self._conc.inputs
        inputs |= self._tissue_rel.inputs 
        inputs |= self._tissue_wex.inputs 
        inputs |= self._conc_to_signal.inputs

        inputs -= {'tacq'}
        inputs -= (self._conc.outputs - self._conc.inputs)
        inputs -= (self._tissue_rel.outputs - self._tissue_rel.inputs)
        inputs -= (self._tissue_wex.outputs - self._tissue_wex.inputs)
        return inputs 
    
    def _outputs(self) -> set:
        outputs = self._conc.outputs
        outputs |= self._conc_to_signal.outputs 
        return outputs

    def _run(self, p: dict=None) -> dict:
        p |= self._conc.run(p)
        p |= self._tissue_rel.run(p) 
        p |= self._tissue_wex.run(p)
        
        p['tacq'] = p['dt'] * (p['ci_li_1i'].size - 1)
        p |= self._conc_to_signal.run(p)
        return p

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, data:dict=None): 
        p = self._default_data()
        
        n_channels = sequence_channels(self._state['sequence'])
        components = 1 if self._state['magnitude'] else 2
        n0 = 1
        Scal = np.zeros((n_channels, components, n0))
        Scal[:, 0, :] = 1

        p |= {
            'iScal_li': np.arange(n0, dtype=int),
            'Scal_li': Scal, 
        }
        nt = 180
        ci = np.ones(nt)
        p[f'ci_li'] = ci if '1I' in self._state['kinetics'] else (ci, ci)

        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, fname:str=None, show=True):
        plt.plot(results['tS_li'], results['S_li'][0, 0, :], 'ro')

        if fname: 
            plt.savefig(fname)
        if show: 
            plt.show()
        else: 
            plt.close() 