# +--------------------------------------------------------------------------------------------------+
# |                              TissueX - all options (n = 11)                               |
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
# | water_exchange | FF, FN, FR, NF, NN, NR, RF, RN, RR                                 | FF         |
# | kinetics       | 2CU, 2CX, FX, HF, HFU, NX, NXP, U, WV                              | 2CX        |
# | baseline       | literature, measured                                               | literature |
# +--------------------------------------------------------------------------------------------------+

# +------------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                            TissueX - all inputs (n = 46)                                                            |
# +----------------+------------+----------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | Key            | Unit       | Name                                                     | Group           | Init       | Bounds         | DICOM | OSIPI     |
# +----------------+------------+----------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | agent          |            | contrast agent generic name                              | Indicator       | gadoterate |                |       |           |
# | c_ar           | mmol/mL    | concentration in the artery                              | Indicator       | 0.005      | (0, 1)         |       |           |
# +----------------+------------+----------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | NSR            |            | noise-to-signal ratio                                    | Signal          | 0.0        | (0, 100000.0)  |       |           |
# | S0             | a.u.       | signal scaling factor                                    | Signal          | 1.0        | (0, 5)         |       | Q.MS1.010 |
# | Scal           | a.u.       | calibration signal                                       | Signal          | 1.0        | (0, 5)         |       | Q.MS1.002 |
# | iScal          |            | indices of calibration signal                            | Signal          | 0          |                |       |           |
# | iStrig         |            | indices of the signal trigger                            | Signal          | None       |                |       |           |
# +----------------+------------+----------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | FA             | deg        | flip angle                                               | Sequence        | 15         | (0, 180)       |       |           |
# | Nk0            |            | number of acquired phase lines to the center of k-space  | Sequence        | 64         | (0, 1000)      |       |           |
# | Nph            |            | number of acquired phase lines in k-space                | Sequence        | 128        | (0, 1000)      |       |           |
# | Nz             |            | number of slices in a multi-slice acquisition            | Sequence        | 64         | (0, 1000)      |       |           |
# | PA             | deg        | preparation Pulse Flip Angle                             | Sequence        | 90         | (0, 180)       |       |           |
# | TA             | sec        | acquisition time                                         | Sequence        | 2.0        | (0, 30)        |       |           |
# | TD             | sec        | prepulse delay                                           | Sequence        | 0.05       | (0, 1)         |       |           |
# | TE             | sec        | echo time                                                | Sequence        | 0.001      | (0, 10)        |       |           |
# | TE1            | sec        | first echo time in a multi-echo sequence                 | Sequence        | 0.001      | (0, 1)         |       |           |
# | TE2            | sec        | second echo time in a multi-echo sequence                | Sequence        | 0.005      | (0, 1)         |       |           |
# | TP             | sec        | preparation delay                                        | Sequence        | 0.05       | (0, 1)         |       |           |
# | TR             | sec        | repetition time                                          | Sequence        | 0.005      | (0, 1)         |       |           |
# | field_strength | T          | magnetic field strength                                  | Sequence        | 3          | (0, 20)        |       |           |
# | iz             |            | slice number in a multi-slice acquisition                | Sequence        | 0          | (0, 1000)      |       |           |
# | tstart         | sec        | start of the acquisition                                 | Sequence        | 0          | (0, 10000.0)   |       |           |
# +----------------+------------+----------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | B1corr         |            | B1-correction factor                                     | Electromagnetic | 1          | (0, 5)         |       |           |
# | R1_b           | Hz         | tissue R1 in the blood                                   | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_bi          | Hz         | tissue R1 in blood and interstitium                      | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_c           | Hz         | tissue R1 in cells                                       | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_i           | Hz         | tissue R1 in interstitium                                | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_ic          | Hz         | tissue R1 in interstitium and cells                      | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_ti          | Hz         | tissue R1 in the tissue                                  | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | me             | A cm2/mL   | equilibrium magnetization                                | Electromagnetic | 1          | (0, 5)         |       |           |
# +----------------+------------+----------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | F_b            | mL/sec/cm3 | flow per unit tissue in the blood                        | Physiological   | 0.02       | (0, 1)         |       |           |
# | H              |            | hematocrit                                               | Physiological   | 0.45       | (0, 1)         |       |           |
# | Ktrans         | mL/sec/cm3 | plasma clearance                                         | Physiological   | 0.015      | (0.0, 0.1)     |       |           |
# | P              |            | porosity                                                 | Physiological   | 0.3        | (0, 1)         |       |           |
# | PS             | mL/sec/cm3 | permeability-surface area product                        | Physiological   | 0.003      | (0, 1)         |       |           |
# | PSc            | mL/sec/cm3 | transcytolemmal water permeability-surface area product  | Physiological   | 0.03       | (0, 100)       |       |           |
# | PSe            | mL/sec/cm3 | transendothelial water permeability-surface area product | Physiological   | 0.03       | (0, 100)       |       |           |
# | T_ar           | sec        | mean transit time in the artery                          | Physiological   | 30         | (0.1, 60)      |       |           |
# | v_b            | mL/cm3     | volume fraction in the blood                             | Physiological   | 0.1        | (0.001, 0.999) |       |           |
# | v_bi           | mL/cm3     | volume fraction in blood and interstitium                | Physiological   | 1          | (0, 1)         |       |           |
# | v_c            | mL/cm3     | volume fraction in cells                                 | Physiological   | 0.6        | (0.001, 0.999) |       |           |
# | v_e            | mL/cm3     | volume fraction in extracellular space                   | Physiological   | 0.3        | (0.01, 0.6)    |       |           |
# | v_i            | mL/cm3     | volume fraction in interstitium                          | Physiological   | 0.3        | (0.001, 0.999) |       |           |
# | v_ic           | mL/cm3     | volume fraction in interstitium and cells                | Physiological   | 1          | (0, 1)         |       |           |
# | v_ti           | mL/cm3     | volume fraction in the tissue                            | Physiological   | 1          | (0, 1)         |       |           |
# +----------------+------------+----------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | dt             | sec        | pseudo-continuous time step                              | Hyperparameters | 0.5        |                |       |           |
# +------------------------------------------------------------------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------+
# |                                TissueX - all outputs (n = 13)                                |
# +-----+----------+-----------------------------+-----------------+-------+--------+-------+-----------+
# | Key | Unit     | Name                        | Group           | Init  | Bounds | DICOM | OSIPI     |
# +-----+----------+-----------------------------+-----------------+-------+--------+-------+-----------+
# | C   | mmol/cm3 | tissue concentration        | Indicator       | 0.005 | (0, 1) |       |           |
# | ci  | mmol/mL  | inlet concentration         | Indicator       | 0.005 |        |       |           |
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
from dcmri.core.sequences import sequence_channels
from dcmri.core.module import Module
from dcmri.modules_kinetics_conc import ConcTissueX
from dcmri.modules_tissues.modules_tissue_x import KineticsTissueX, RelaxivityTissueX, WaterExchangeTissueX
from dcmri.modules_signal import ConcToSignal


options = deepcopy(
    ConcToSignal._options | 
    WaterExchangeTissueX._options | 
    RelaxivityTissueX._options | 
    ConcTissueX._options)
options['inflow'].discard('inlet')
options.pop('tof_corr')

default_state = deepcopy(
    ConcToSignal._default_state | 
    WaterExchangeTissueX._default_state | 
    RelaxivityTissueX._default_state | 
    ConcTissueX._default_state)
default_state.pop('tof_corr')


class TissueX(Module):
    """Whole-body model for the aorta and liver signal."""

    _options = options
    _default_state = default_state

    def _init(self):
        self._pars = KineticsTissueX()
        self._tissue_rel = RelaxivityTissueX()
        self._tissue_wex = WaterExchangeTissueX()
        self._conc = ConcTissueX()
        self._conc_to_signal = ConcToSignal()

    def _set(self, state:dict=None):
        self._pars.set(state)
        self._tissue_rel.set(state)
        self._tissue_wex.set(state)
        self._conc.set(state)
        self._conc_to_signal.set(state)

    def _inputs(self) -> set:
        inputs = self._pars.inputs
        inputs |= self._conc.inputs
        inputs |= self._tissue_rel.inputs 
        inputs |= self._tissue_wex.inputs 
        inputs |= self._conc_to_signal.inputs

        inputs -= {'tacq'}
        inputs -= self._pars.outputs
        inputs -= (self._conc.outputs - self._conc.inputs)
        inputs -= (self._tissue_rel.outputs - self._tissue_rel.inputs)
        inputs -= (self._tissue_wex.outputs - self._tissue_wex.inputs)
        return inputs 
    
    def _outputs(self) -> set:
        outputs = self._conc.outputs
        outputs |= self._conc_to_signal.outputs 
        return outputs

    def _run(self, p: dict=None):
        p |= self._pars.run(p)
        p |= self._conc.run(p)
        p |= self._tissue_rel.run(p) 
        p |= self._tissue_wex.run(p) 

        p['tacq'] = p['dt'] * (p['ci'].size - 1)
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
            'iScal': np.arange(n0, dtype=int),
            'Scal': Scal, 
        }
        nt = 180
        ci = np.ones(nt)
        p['c_ar'] = ci

        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, xlim:list=None, fname:str=None, show=True):
        if xlim is None:
            xlim = [results['tR'][0], results['tR'][-1]]
        xlim = np.array(xlim) / 60

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        fig.subplots_adjust(hspace=0.3, wspace=0.3)

        ax[0].set_title('MRI signal')
        for i in range(results['S'].shape[0]):
            for j in range(results['S'].shape[1]):
                ax[0].plot(results['tS'] / 60, results['S'][i, j, :], linestyle='-', linewidth=3.0, color='darkblue', label='Prediction')
        ax[0].set(xlabel='Time (min)', ylabel='Signal (a.u.)', xlim=xlim)
        ax[0].legend()

        relax_comp = plot_labels(self._state['kinetics'], self._state['water_exchange'])
    
        ax[1].set_title('Tissue concentration')
        ax[1].plot(results['tC'] / 60, 1000 * results['ci'], '-', linewidth=3, color='darkred', label='Arterial blood')
        if results['C'].shape[0] == 2:
            ax[1].plot(results['tC'] / 60, 1000 * results['C'][0,:], linestyle='-', linewidth=3.0, color='darkred', label='Tissue blood')
            ax[1].plot(results['tC'] / 60, 1000 * results['C'][1,:], linestyle='-', linewidth=3.0, color='darkcyan', label='Interstitium')
        else:
            ax[1].plot(results['tC'] / 60, 1000 * results['C'][0,:], linestyle='-', linewidth=3.0, color='darkblue', label='Tissue') 
        ax[1].set(xlabel='Time (min)', ylabel='Concentration (mM)', xlim=xlim)
        ax[1].legend()


        ax[2].set_title('Magnetization')
        M = np.linalg.norm(results['M'], axis=1)
        for ch in range(M.shape[0]):
            for i in range(M.shape[1]):
                ax[2].plot(results['tM'] / 60, M[ch, i, :], linestyle='-', linewidth=3.0, color=COLOR[relax_comp[i]], label=relax_comp[i])
        ax[2].set(xlabel='Time (min)', ylabel='Magnetization (A/cm)', xlim=xlim)
        ax[2].legend()

        if fname is not None: 
            plt.savefig(fname=fname)
        if show: 
            plt.show()
        else: 
            plt.close()



COLOR = {
    'Plasma': 'darkred',
    'Interstitium': 'steelblue',
    'Extracellular': 'dimgrey',
    'Tissue': 'darkgrey',
    'Tissue blood': 'darkred',
    'Extravascular': 'blue',
    'Tissue cells': 'lightblue',
    'Tissue blood + Interstitium': 'purple',
}

def plot_labels(kin, wex) -> list:
    if wex == 'FF':
        return ['Tissue']

    if wex in ['RR', 'NN', 'NR', 'RN']:
        if kin == 'WV':
            return ['Interstitium', 'Tissue cells']
        else:
            return ['Tissue blood', 'Interstitium', 'Tissue cells']

    if wex in ['RF', 'NF']:
        if kin == 'WV':
            return ['Extravascular']
        else:
            return ['Tissue blood', 'Extravascular']

    if wex in ['FR', 'FN']:
        if kin == 'WV':
            return ['Interstitium', 'Tissue cells']
        else:
            return ['Tissue blood + Interstitium', 'Tissue cells']

