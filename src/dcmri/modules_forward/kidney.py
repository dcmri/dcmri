# +--------------------------------------------------------------------------------------------------+
# |                               Kidney - all options (n = 11)                               |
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
# | kinetics       | 2CF, 2CFU, 2PF, 2PFU, CPF, FN, HF, HFU                             | 2CF        |
# +--------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                            Kidney - all inputs (n = 41)                                                            |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | Key            | Unit       | Name                                                    | Group           | Init       | Bounds         | DICOM | OSIPI     |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | agent          |            | contrast agent generic name                             | Indicator       | gadoterate |                |       |           |
# | c_ar           | mmol/mL    | concentration in the artery                             | Indicator       | 0.005      | (0, 1)         |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | NSR_ki         |            | noise-to-signal ratio in the kidney                     | Signal          | 0.0        | (0, 100000.0)  |       |           |
# | S0_ki          | a.u.       | signal scaling factor in the kidney                     | Signal          | 1.0        | (0, 5)         |       | Q.MS1.010 |
# | Scal_ki        | a.u.       | calibration signal in the kidney                        | Signal          | 1.0        | (0, 5)         |       | Q.MS1.002 |
# | iScal_ki       |            | indices of calibration signal in the kidney             | Signal          | 0          |                |       |           |
# | iStrig_ki      |            | indices of the signal trigger in the kidney             | Signal          | None       |                |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | FA             | deg        | flip angle                                              | Sequence        | 15         | (0, 180)       |       |           |
# | Nk0            |            | number of acquired phase lines to the center of k-space | Sequence        | 64         | (0, 1000)      |       |           |
# | Nph            |            | number of acquired phase lines in k-space               | Sequence        | 128        | (0, 1000)      |       |           |
# | Nz             |            | number of slices in a multi-slice acquisition           | Sequence        | 64         | (0, 1000)      |       |           |
# | PA             | deg        | preparation Pulse Flip Angle                            | Sequence        | 90         | (0, 180)       |       |           |
# | TA             | sec        | acquisition time                                        | Sequence        | 2.0        | (0, 30)        |       |           |
# | TD             | sec        | prepulse delay                                          | Sequence        | 0.05       | (0, 1)         |       |           |
# | TE             | sec        | echo time                                               | Sequence        | 0.001      | (0, 10)        |       |           |
# | TE1            | sec        | first echo time in a multi-echo sequence                | Sequence        | 0.001      | (0, 1)         |       |           |
# | TE2            | sec        | second echo time in a multi-echo sequence               | Sequence        | 0.005      | (0, 1)         |       |           |
# | TP             | sec        | preparation delay                                       | Sequence        | 0.05       | (0, 1)         |       |           |
# | TR             | sec        | repetition time                                         | Sequence        | 0.005      | (0, 1)         |       |           |
# | field_strength | T          | magnetic field strength                                 | Sequence        | 3          | (0, 20)        |       |           |
# | iz             |            | slice number in a multi-slice acquisition               | Sequence        | 0          | (0, 1000)      |       |           |
# | tstart         | sec        | start of the acquisition                                | Sequence        | 0          | (0, 10000.0)   |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | B1corr_ki      |            | B1-correction factor in the kidney                      | Electromagnetic | 1          | (0, 5)         |       |           |
# | R1_b           | Hz         | tissue R1 in the blood                                  | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_c           | Hz         | tissue R1 in cells                                      | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_u           | Hz         | tissue R1 in tubuli                                     | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | me             | A cm2/mL   | equilibrium magnetization                               | Electromagnetic | 1          | (0, 5)         |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | FF             |            | filtration fraction                                     | Physiological   | 0.1        | (0, 0.5)       |       |           |
# | F_b_ki         | mL/sec/cm3 | flow per unit tissue in blood of the kidney             | Physiological   | 0.02       | (0, 1)         |       |           |
# | F_p_ki         | mL/sec/cm3 | flow per unit tissue in plasma of the kidney            | Physiological   | 0.02       | (0, 1)         |       |           |
# | F_u            | mL/sec/cm3 | flow per unit tissue in tubuli                          | Physiological   | 0.005      | (0, 0.05)      |       |           |
# | PSw            | mL/sec/cm3 | water permeability-surface area product                 | Physiological   | 0.03       | (0, 100)       |       |           |
# | T_ar           | sec        | mean transit time in the artery                         | Physiological   | 30         | (0.1, 60)      |       |           |
# | T_u            | sec        | mean transit time in tubuli                             | Physiological   | 120        | (0, 600)       |       |           |
# | h_u            | Hz         | transit time distribution in tubuli                     | Physiological   | 1.0        | (0.1, 60)      |       |           |
# | v_b            | mL/cm3     | volume fraction in the blood                            | Physiological   | 0.1        | (0.001, 0.999) |       |           |
# | v_c            | mL/cm3     | volume fraction in cells                                | Physiological   | 0.6        | (0.001, 0.999) |       |           |
# | v_ki           | mL/cm3     | volume fraction in the kidney                           | Physiological   | 1          | (0, 1)         |       |           |
# | v_p_ki         | mL/cm3     | volume fraction in plasma of the kidney                 | Physiological   | 0.15       | (0, 0.3)       |       |           |
# | v_u            | mL/cm3     | volume fraction in tubuli                               | Physiological   | 1          | (0, 1)         |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | dt             | sec        | pseudo-continuous time step                             | Hyperparameters | 0.5        |                |       |           |
# +-----------------------------------------------------------------------------------------------------------------------------------------------------------+

# +---------------------------------------------------------------------------------------------------------------------------+
# |                                            Kidney - all outputs (n = 13)                                           |
# +--------+------------+-------------------------------------------+-----------------+-------+-----------+-------+-----------+
# | Key    | Unit       | Name                                      | Group           | Init  | Bounds    | DICOM | OSIPI     |
# +--------+------------+-------------------------------------------+-----------------+-------+-----------+-------+-----------+
# | C_ki   | mmol/cm3   | tissue concentration in the kidney        | Indicator       | 0.005 | (0, 1)    |       |           |
# | tC_ki  | sec        | concentration time points in the kidney   | Indicator       | 0.0   |           |       |           |
# +--------+------------+-------------------------------------------+-----------------+-------+-----------+-------+-----------+
# | S0_ki  | a.u.       | signal scaling factor in the kidney       | Signal          | 1.0   | (0, 5)    |       | Q.MS1.010 |
# | S_ki   | a.u.       | signal in the kidney                      | Signal          | 1.0   | (0, 5)    |       |           |
# | tS_ki  | sec        | signal time points in the kidney          | Signal          | 0.0   |           |       |           |
# +--------+------------+-------------------------------------------+-----------------+-------+-----------+-------+-----------+
# | M_ki   | A/cm       | magnetization in the kidney               | Electromagnetic | 1     | (0, 5)    |       |           |
# | R1_ki  | Hz         | tissue R1 in the kidney                   | Electromagnetic | 0.65  | (0, 5)    |       |           |
# | R1i_ki | Hz         | inlet R1 in the kidney                    | Electromagnetic | 0.65  | (0, 5)    |       |           |
# | R2_ki  | Hz         | tissue R2 in the kidney                   | Electromagnetic | 2.0   | (0, 5)    |       |           |
# | R2s_ki | Hz         | tissue R2* in the kidney                  | Electromagnetic | 20    | (0, 5)    |       |           |
# | tM_ki  | sec        | magnetization time points in the kidney   | Electromagnetic | 0.0   |           |       |           |
# | tR_ki  | sec        | relaxation rate time points in the kidney | Electromagnetic | 0.0   |           |       |           |
# +--------+------------+-------------------------------------------+-----------------+-------+-----------+-------+-----------+
# | F_u    | mL/sec/cm3 | flow per unit tissue in tubuli            | Physiological   | 0.005 | (0, 0.05) |       |           |
# +---------------------------------------------------------------------------------------------------------------------------+

from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.quantity import Qty, quantity_data
from dcmri.core.sequences import sequence_channels
from dcmri.core.module import Module
from dcmri.modules_tissues.modules_kidney import RelaxivityKidney, WaterExchangeKidney
from dcmri.modules_kinetics_conc import ConcKidney
from dcmri.modules_signal import ConcToSignal


roi = 'ki'

options = deepcopy(
    ConcToSignal._options | 
    WaterExchangeKidney._options | 
    RelaxivityKidney._options | 
    ConcKidney._options)
options['inflow'].discard('inlet')
options.pop('tof_corr')

default_state = deepcopy(
    ConcToSignal._default_state | 
    WaterExchangeKidney._default_state | 
    RelaxivityKidney._default_state | 
    ConcKidney._default_state)
default_state.pop('tof_corr')


class Kidney(Module):
    """Whole-body model for the aorta and liver signal."""
    _options = options
    _default_state = default_state

    def _init(self):
        self._conc = ConcKidney()
        self._conc_to_signal = ConcToSignal()
        self._tissue_rel = RelaxivityKidney()
        self._tissue_wex = WaterExchangeKidney()

    def _set(self, state:dict=None):
        self._conc.set(state)
        self._conc_to_signal.set(state)
        self._tissue_rel.set(state)
        self._tissue_wex.set(state)

        self._conc.map(omap={'ci_ki': 'ci_ki_in'})

        iomap_roi = {k: Qty(k, roi=roi).key for k in self._tissue_rel._outputs() | self._tissue_wex._outputs()}
        self._tissue_rel.map(imap=iomap_roi, omap=iomap_roi)
        self._tissue_wex.map(imap=iomap_roi, omap=iomap_roi)

        iomap_roi |= {'ci': 'ci_ki_in'}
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
        outputs -= {'ci_ki_in'} 
        return outputs

    def _run(self, p: dict=None) -> dict:
        p |= self._conc.run(p)
        p |= self._tissue_rel.run(p) 
        p |= self._tissue_wex.run(p) 

        p['tacq'] = p['dt'] * (p['ci_ki_in'].size - 1)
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
            'iScal_ki': np.arange(n0, dtype=int),
            'Scal_ki': Scal,
        }
        nt = 180
        ci = np.ones(nt)
        p['c_ar'] = ci

        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, fname:str=None, show=True):
        plt.plot(results['tS_ki'], results['S_ki'][0, 0, :], 'ro')

        if fname: 
            plt.savefig(fname)
        if show: 
            plt.show()
        else: 
            plt.close() 