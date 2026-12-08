# +--------------------------------------------------------------------------------------------------+
# |                              InverseCortMed - all options (n = 10)                               |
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
# |                                                           InverseCortMed - all inputs (n = 61)                                                           |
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
# | S_kc           | a.u.       | signal in the kidney cortex                             | Signal          | 1.0        | (0, 5)        |       |           |
# | S_km           | a.u.       | signal in the kidney medulla                            | Signal          | 1.0        | (0, 5)        |       |           |
# | Scal_kc        | a.u.       | calibration signal in the kidney cortex                 | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | Scal_km        | a.u.       | calibration signal in the kidney medulla                | Signal          | 1.0        | (0, 5)        |       | Q.MS1.002 |
# | iScal_kc       |            | indices of calibration signal in the kidney cortex      | Signal          | 0          |               |       |           |
# | iScal_km       |            | indices of calibration signal in the kidney medulla     | Signal          | 0          |               |       |           |
# | iStrig_kc      |            | indices of the signal trigger in the kidney cortex      | Signal          | None       |               |       |           |
# | iStrig_km      |            | indices of the signal trigger in the kidney medulla     | Signal          | None       |               |       |           |
# | nb             | a.u.       | number of baseline time points                          | Signal          | 1          |               |       |           |
# | pfree          | a.u.       | set of free parameters                                  | Signal          | 1          |               |       |           |
# | tS_kc          | sec        | signal time points in the kidney cortex                 | Signal          | 0.0        |               |       |           |
# | tS_km          | sec        | signal time points in the kidney medulla                | Signal          | 0.0        |               |       |           |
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

# +-----------------------------------------------------------------------------------------------------------------+
# |                                       InverseCortMed - all outputs (n = 4)                                      |
# +-------+------+------------------------------------------------+-----------------+------+--------+-------+-------+
# | Key   | Unit | Name                                           | Group           | Init | Bounds | DICOM | OSIPI |
# +-------+------+------------------------------------------------+-----------------+------+--------+-------+-------+
# | loss  | a.u. | loss value of optimized model                  | Signal          | 1    |        |       |       |
# | pcov  | a.u. | dictionary with covariances of free parameters | Signal          | 1    |        |       |       |
# | popt  | a.u. | dictionary of optimized free parameter values  | Signal          | 1    |        |       |       |
# | psdev | a.u. | dictionary with parameter standard deviations  | Signal          | 1    |        |       |       |
# +-----------------------------------------------------------------------------------------------------------------+
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np

from dcmri.core.module import Module
from dcmri.core.quantity import Qty, quantity_data, update_bounds
from dcmri.core.sequences import sequence_repetition_time
from dcmri.functions_utils.fit import train_brute, save_results, read_results, plot_pcov, plot_pvar
from dcmri.modules_signal_to_conc import SignalToConc
from dcmri.modules_forward.cort_med import CortMed as ForwardModel

options = deepcopy(ForwardModel._options) | {'aif': {'fixed', 'measured'}}
default_state = deepcopy(ForwardModel._default_state) | {'aif': 'fixed', 'calibrate': True}

ROIS = ['kc', 'km']

class InverseCortMed(Module):
    _options = options
    _default_state = default_state

    def _init(self):
        self._forward = ForwardModel()
        self._sig2conc = SignalToConc()

    def _set(self, state:dict=None):
        self._forward.set(state)
        if state['aif'] == 'measured':
            self._sig2conc.set(state)

    def _predict(self, p):
        pred = self._forward.run(p)
        return tuple([pred[f'S_{roi}'][:, :, :len(p[f'tS_{roi}'])].reshape(-1) for i, roi in enumerate(ROIS)])

    def _preproc(self, p):
        # Reshape signal if needed
        for roi in ROIS:
            if p[f'S_{roi}'].ndim == 1:
                p[f'S_{roi}'] = p[f'S_{roi}'].reshape(1, 1, -1)

        # Set calibration signal
        if self._state['calibrate']:
            for roi in ROIS:
                p[f'Scal_{roi}'] = p[f'S_{roi}'][:, :, :p['nb']]
                p[f'iScal_{roi}'] = np.arange(p['nb'])

        # Derive AIF if needed
        if self._state['aif'] == 'measured':
            tr = sequence_repetition_time(self._state['sequence'], p)
            tmax = max(p['tS_ar']) + 2 * (tr + p['dt'])
            t = np.arange(0, tmax, p['dt'])
            c_ar = self._sig2conc.run(p | {'S': p['S_ar'], 'R1b': p['R1_b']})['C']
            p['c_ar'] = np.interp(t, p['tS_ar'], c_ar) 

    def _pfree(self):
        inputs = self._forward.inputs
        pfree = {p for p in inputs if Qty(p).group=='physiological'}
        if not self._state['calibrate']:
            pfree |= {f'S0_{roi}' for roi in ROIS}
        return {p: Qty(p).bounds for p in pfree}
    
    def _run(self, p: dict=None, **kwargs) -> dict:
        self._preproc(p) 

        # Initialize pfree if needed
        if p['pfree'] is None:
            p['pfree'] = self.pfree() 
        p['pfree'] = update_bounds(p['pfree'], value=p, all=False)

        # Compute inverse
        signal = tuple([p[f'S_{roi}'].reshape(-1) for roi in ROIS])
        output = train_brute(self._predict, signal, p, p['pfree'], **kwargs)

        return p | output # include c_ar

    def _inputs(self) -> set:
        inputs = self._forward.inputs
        inputs |= {'pfree'}
        for roi in ROIS:
            inputs |= {f'tS_{roi}', f'S_{roi}'}
        if self._state['calibrate']:
            inputs |= {'nb'}
            for roi in ROIS:
                inputs |= {f'Scal_{roi}', f'iScal_{roi}'}
        return inputs  
    
    def _outputs(self) -> set:
        outputs = {'popt', 'psdev', 'pcov', 'loss'}
        if self._state['aif'] == 'measured':
            outputs |= {'c_ar'}
        return outputs

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, data: dict=None): 
        p = self._default_data()

        pfree = {'F_p_ki': (0, 1), 'E_ki': (0, 1)}
        p |= {
            'nb': 5,
            'pfree': {k: v for k, v in pfree.items() if k in self._inputs()},
        }
        p |= self._forward.dummy_data()
        pred = self._forward.run(p)
        for roi in ROIS:
            p |= {
                f'tS_{roi}': pred[f'tS_{roi}'],
                f'S_{roi}': pred[f'S_{roi}'],
            }
        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, xlim:list=None, fname:str=None, show=True):
        if results is None:
            results = self._run(data)
        p = data | results['popt']

        self._preproc(p)
        pred = self._forward.run(p)

        if xlim is None: 
            xlim = [pred['tR'][0], pred['tR'][-1]]
        xlim = np.array(xlim) / 60

        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))

        # Plot signals
        def plot_data(t, s, ti, si, ax, clr):
            ax.set_title('MRI Signal Prediction')
            for i in range(si.shape[0]):
                for j in range(si.shape[1]):
                    ax.plot(ti / 60, si[i, j, :], marker='o', color=clr[0], alpha=0.5, label='Data')
                    ax.plot(t / 60, s[i, j, :], linestyle='-', color=clr[1], linewidth=3, label='Prediction')                
            ax.set_xlabel('Time (min)')
            ax.set_ylabel('Signal (a.u.)')
            ax.legend()

        plot_data(pred['tS_kc'], pred['S_kc'], p['tS_kc'], p['S_kc'], ax0, ['lightcoral', 'darkred'])
        plot_data(pred['tS_km'], pred['S_km'], p['tS_km'], p['S_km'], ax0, ['cornflowerblue', 'darkblue'])

        # Plot concentrations
        ax1.set_title('Reconstruction of concentrations.')
        ax1.plot(pred['tC'] / 60, 0 * pred['tC'], color='gray')
        ax1.plot(pred['tC'] / 60, 1000 * p['c_ar'], '-', linewidth=3, color='darkred', label='Arterial Pred')
        ax1.plot(pred['tC'] / 60, 1000 * pred['C_kc'].sum(axis=0), linestyle='-', linewidth=3.0, color='darkred', label='Cortex')
        ax1.plot(pred['tC'] / 60, 1000 * pred['C_km'].sum(axis=0), linestyle='-', linewidth=3.0, color='darkcyan', label='Medulla')
        ax1.set(xlabel='Time (min)', ylabel='Concentration (mM)', xlim=np.array(xlim)/60)
        ax1.legend()

        if fname is not None:
            plt.savefig(fname=fname)
        if show:
            plt.show()
        else:
            plt.close()

    def save(self, result:dict, filepath:str, subj='subject_id', study='study_id'):
        save_results(result, filepath, subj, study)

    def load(self, filepath:str):
        return read_results(filepath)

    def plot_pcov(self, result: dict, fname: str = None, show=True, vmin=-0.025, vmax=0.025):
        plot_pcov(result, fname, show, vmin, vmax)

    def plot_pvar(self, result: dict, fname: str = None, xlim: list = None, show=True):
        plot_pvar(result, fname, xlim, show)