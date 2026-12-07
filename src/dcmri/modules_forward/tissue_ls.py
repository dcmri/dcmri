# +--------------------------------------------------------------------------------------------------+
# |                              TissueLS - all configs (n = 9)                               |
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
# | baseline       | literature, measured                                               | literature |
# +--------------------------------------------------------------------------------------------------+

# +----------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                          TissueLS - all inputs (n = 29)                                                           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | Key            | Unit       | Name                                                    | Group           | Init       | Bounds        | DICOM | OSIPI     |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | agent          |            | contrast agent generic name                             | Indicator       | gadoterate |               |       |           |
# | ci             | mmol/mL    | inlet concentration                                     | Indicator       | 0.005      |               |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | NSR            |            | noise-to-signal ratio                                   | Signal          | 0.0        | (0, 100000.0) |       |           |
# | S0             | a.u.       | signal scaling factor                                   | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | Scal           | a.u.       | calibration signal                                      | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | iScal          |            | indices of calibration signal                           | Signal          | 0          |               |       |           |
# | iStrig         |            | indices of the signal trigger                           | Signal          | None       |               |       |           |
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
# | B1corr         |            | B1-correction factor                                    | Electromagnetic | 1          | (0, 5)        |       |           |
# | R1_t           | Hz         | tissue R1 in tissue                                     | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | me             | A cm2/mL   | equilibrium magnetization                               | Electromagnetic | 1          | (0, 5)        |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | F_b            | mL/sec/cm3 | flow per unit tissue in the blood                       | Physiological   | 0.02       | (0, 1)        |       |           |
# | irf            | mL/sec/cm3 | Impulse response function                               | Physiological   | 0.02       | (0, 10)       |       |           |
# | v_t            | mL/cm3     | volume fraction in tissue                               | Physiological   | 1          | (0, 1)        |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | dt             | sec        | pseudo-continuous time step                             | Hyperparameters | 0.5        |               |       |           |
# +----------------------------------------------------------------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------+
# |                                TissueLS - all outputs (n = 12)                               |
# +-----+----------+-----------------------------+-----------------+-------+--------+-------+-----------+
# | Key | Unit     | Name                        | Group           | Init  | Bounds | DICOM | OSIPI     |
# +-----+----------+-----------------------------+-----------------+-------+--------+-------+-----------+
# | C   | mmol/cm3 | tissue concentration        | Indicator       | 0.005 | (0, 1) |       |           |
# | tC  | sec      | concentration time points   | Indicator       | 0.0   |        |       |           |
# +-----+----------+-----------------------------+-----------------+-------+--------+-------+-----------+
# | S   | a.u.     | signal                      | Signal          | 1.0   | (0, 5) |       |           |
# | S0  | a.u.     | signal scaling factor       | Signal          | 1.0   | (0, 5) |       | Q.MS1.010 |
# | tS  | sec      | signal time points          | Signal          | 0.0   |        |       |           |
# +-----+----------+-----------------------------+-----------------+-------+--------+-------+-----------+
# | M   | A/cm     | magnetization               | Electromagnetic | 1     | (0, 5) |       |           |
# | R1  | Hz       | tissue R1                   | Electromagnetic | 0.65  | (0, 5) |       |           |
# | R1i | Hz       | inlet R1                    | Electromagnetic | 0.65  | (0, 5) |       |           |
# | R2  | Hz       | tissue R2                   | Electromagnetic | 2.0   | (0, 5) |       |           |
# | R2s | Hz       | tissue R2*                  | Electromagnetic | 20    | (0, 5) |       |           |
# | tM  | sec      | magnetization time points   | Electromagnetic | 0.0   |        |       |           |
# | tR  | sec      | relaxation rate time points | Electromagnetic | 0.0   |        |       |           |
# +-----------------------------------------------------------------------------------------------------+

from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.quantity import quantity_data
from dcmri.core.module import Module
from dcmri.core.sequences import sequence_channels
from dcmri.modules_tissues.modules_generic import RelaxivityGeneric, WaterExchangeGeneric
from dcmri.modules_kinetics_conc import ConcTissueLS
from dcmri.modules_signal import ConcToSignal


tissue_rel = RelaxivityGeneric
tissue_wex = WaterExchangeGeneric

options = deepcopy(
    ConcToSignal._options | 
    WaterExchangeGeneric._options | 
    RelaxivityGeneric._options | 
    ConcTissueLS._options)
options['inflow'].discard('inlet')

default_state = deepcopy(
    ConcToSignal._default_state | 
    WaterExchangeGeneric._default_state | 
    RelaxivityGeneric._default_state | 
    ConcTissueLS._default_state)

for discard in ['tof_corr', 'water_exchange']:
    options.pop(discard, None)
    default_state.pop(discard, None)


class TissueLS(Module):
    """Whole-body model for linear and stationary tissues."""
    _options = options
    _default_state = default_state

    def _init(self):
        self._conc = ConcTissueLS()
        self._tissue_rel = RelaxivityGeneric()
        self._tissue_wex = WaterExchangeGeneric()
        self._conc_to_signal = ConcToSignal()

    def _set(self, state:dict=None):
        self._conc.set(state)
        self._tissue_rel.set(state)
        self._tissue_wex.set(state)
        self._conc_to_signal.set(state)

    def _inputs(self) -> set:
        inputs = {'v_t', 'R1_t'}
        inputs |= self._conc.inputs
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

        p['tacq'] = p['dt'] * (p['ci'].size - 1)
        p['v_t'] = [p['v_t']]
        p['R1_t'] = [p['R1_t']]

        p |= self._tissue_rel.run(p) 
        p |= self._tissue_wex.run(p) 
        p |= self._conc_to_signal.run(p)

        return p

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, data:dict=None): 
        n0, nt = 1, 180
        
        n_channels = sequence_channels(self._state['sequence'])
        components = 1 if self._state['magnitude'] else 2
        Scal = np.zeros((n_channels, components, n0))
        Scal[:, 0, :] = 1

        p = self._default_data() 

        ci = p['ci'] * np.ones(nt)
        ci[:30] = 0

        p |= {
            'iScal': np.arange(n0, dtype=int),
            'Scal': Scal, 
            'ci': ci,
            'irf': p['irf'] * np.ones(nt)
        }
        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, fname:str=None, show=True):
        plt.plot(results['tS'], results['S'][0, 0, :], 'ro')

        if fname is not None: 
            plt.savefig(fname=fname)
        if show: 
            plt.show()
        else: 
            plt.close()