# +--------------------------------------------------------------------------------------------------+
# |                               InverseAorta - all options (n = 16)                                |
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
# | tof_corr       | False, True                                                        | False      |
# | magnitude      | False, True                                                        | True       |
# | trigger        | False, True                                                        | False      |
# | calibrate      | False, True                                                        | False      |
# | baseline       | literature, measured                                               | literature |
# | heartlung      | chain, comp, pfcomp                                                | pfcomp     |
# | organs         | 2cxm, comp                                                         | comp       |
# | kidneys        | None, comp, pass, plug                                             | None       |
# | liver          | None, comp, pass, plug                                             | None       |
# | lagut          | None, comp, pass, plucom                                           | None       |
# | bolus          | double, single                                                     | single     |
# +--------------------------------------------------------------------------------------------------+

# +--------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                           InverseAorta - all inputs (n = 56)                                                           |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | Key            | Unit     | Name                                                    | Group           | Init       | Bounds        | DICOM | OSIPI     |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | agent          |          | contrast agent generic name                             | Indicator       | gadoterate |               |       |           |
# | bdel           | sec      | delay in a double injection                             | Indicator       | 30         | (-30, 30)     |       |           |
# | dose           | mL/kg    | contrast agent dose                                     | Indicator       | 0.1        | (0, 0.2)      |       |           |
# | dose_1         | mL/kg    | 1st contrast agent dose                                 | Indicator       | 0.1        | (0, 0.2)      |       |           |
# | dose_2         | mL/kg    | 2nd contrast agent dose                                 | Indicator       | 0.1        | (0, 0.2)      |       |           |
# | rate           | mL/s     | injection rate                                          | Indicator       | 1          | (0, 10)       |       |           |
# | rate_1         | mL/s     | 1st injection rate                                      | Indicator       | 1          | (0, 10)       |       |           |
# | rate_2         | mL/s     | 2nd injection rate                                      | Indicator       | 1          | (0, 10)       |       |           |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | NSR            |          | noise-to-signal ratio                                   | Signal          | 0.0        | (0, 100000.0) |       |           |
# | S              | a.u.     | signal                                                  | Signal          | 1.0        | (0, 5)        |       |           |
# | S0             | a.u.     | signal scaling factor                                   | Signal          | 1.0        | (0, 5)        |       | Q.MS1.010 |
# | iStrig         |          | indices of the signal trigger                           | Signal          | None       |               |       |           |
# | nb             | a.u.     | number of baseline time points                          | Signal          | 1          |               |       |           |
# | pfree          | a.u.     | set of free parameters                                  | Signal          | 1          |               |       |           |
# | tS             | sec      | signal time points                                      | Signal          | 0.0        |               |       |           |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | FA             | deg      | flip angle                                              | Sequence        | 15         | (0, 180)      |       |           |
# | Nk0            |          | number of acquired phase lines to the center of k-space | Sequence        | 64         | (0, 1000)     |       |           |
# | Nph            |          | number of acquired phase lines in k-space               | Sequence        | 128        | (0, 1000)     |       |           |
# | Nz             |          | number of slices in a multi-slice acquisition           | Sequence        | 64         | (0, 1000)     |       |           |
# | PA             | deg      | preparation Pulse Flip Angle                            | Sequence        | 90         | (0, 180)      |       |           |
# | SA             | deg      | saturation Slab Flip Angle                              | Sequence        | 0          | (0, 180)      |       |           |
# | TA             | sec      | acquisition time                                        | Sequence        | 2.0        | (0, 30)       |       |           |
# | TD             | sec      | prepulse delay                                          | Sequence        | 0.05       | (0, 1)        |       |           |
# | TE             | sec      | echo time                                               | Sequence        | 0.001      | (0, 10)       |       |           |
# | TE1            | sec      | first echo time in a multi-echo sequence                | Sequence        | 0.001      | (0, 1)        |       |           |
# | TE2            | sec      | second echo time in a multi-echo sequence               | Sequence        | 0.005      | (0, 1)        |       |           |
# | TP             | sec      | preparation delay                                       | Sequence        | 0.05       | (0, 1)        |       |           |
# | TR             | sec      | repetition time                                         | Sequence        | 0.005      | (0, 1)        |       |           |
# | field_strength | T        | magnetic field strength                                 | Sequence        | 3          | (0, 20)       |       |           |
# | iz             |          | slice number in a multi-slice acquisition               | Sequence        | 0          | (0, 1000)     |       |           |
# | tacq           | sec      | acquisition duration                                    | Sequence        | 240        | (0, 10000.0)  |       |           |
# | tstart         | sec      | start of the acquisition                                | Sequence        | 0          | (0, 10000.0)  |       |           |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | B1corr         |          | B1-correction factor                                    | Electromagnetic | 1          | (0, 5)        |       |           |
# | R1_b           | Hz       | tissue R1 in the blood                                  | Electromagnetic | 0.65       | (0, 5)        |       |           |
# | me             | A cm2/mL | equilibrium magnetization                               | Electromagnetic | 1          | (0, 5)        |       |           |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | CO             | mL/sec   | cardiac output                                          | Physiological   | 100        | (0, 500)      |       |           |
# | D_hl           |          | transit time dispersion in the heart and Lungs          | Physiological   | 0.2        | (0.01, 0.99)  |       |           |
# | E_or           |          | extraction fraction in the organs                       | Physiological   | 0.15       | (0, 0.5)      |       |           |
# | TF             | sec      | inflow time                                             | Physiological   | 0.5        | (0, 10)       |       |           |
# | T_b_or         | sec      | mean transit time in blood of the organs                | Physiological   | 20         | (0, 60)       |       |           |
# | T_e_li         | sec      | mean transit time in extracellular space of the liver   | Physiological   | 30.0       | (0.1, 60)     |       |           |
# | T_e_or         | sec      | mean transit time in extracellular space of the organs  | Physiological   | 120        | (0, 800)      |       |           |
# | T_gu           | sec      | mean transit time in the gut                            | Physiological   | 30         | (0.1, 60)     |       |           |
# | T_hl           | sec      | mean transit time in the heart and Lungs                | Physiological   | 10         | (0, 30)       |       |           |
# | T_la           | sec      | mean transit time in the liver artery                   | Physiological   | 30         | (0.1, 60)     |       |           |
# | T_p_lk         | sec      | mean transit time in plasma of the left kidney          | Physiological   | 5          | (0, 30)       |       |           |
# | T_p_rk         | sec      | mean transit time in plasma of the right kidney         | Physiological   | 5          | (0, 30)       |       |           |
# | ffa            |          | arterial flow fraction                                  | Physiological   | 0.2        | (0, 1)        |       |           |
# | vr_li          |          | Venous return in the liver                              | Physiological   | 0.15       | (0, 1)        |       |           |
# | vr_lk          |          | Venous return in the left kidney                        | Physiological   | 0.15       | (0, 1)        |       |           |
# | vr_or          |          | Venous return in the organs                             | Physiological   | 0.9        | (0, 1)        |       |           |
# | vr_rk          |          | Venous return in the right kidney                       | Physiological   | 0.15       | (0, 1)        |       |           |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | dose_tolerance |          | dose tolerance                                          | Hyperparameters | 0.1        |               |       |           |
# | dt             | sec      | pseudo-continuous time step                             | Hyperparameters | 0.5        |               |       |           |
# +----------------+----------+---------------------------------------------------------+-----------------+------------+---------------+-------+-----------+
# | vol_ao         | cm3      | ROI volume in the aorta                                 | Whole-body      | 10         | (0.0, 1000)   |       |           |
# | weight         | kg       | body weight                                             | Whole-body      | 70         | (0, 300)      |       |           |
# +--------------------------------------------------------------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------+
# |                                        InverseAorta - all outputs (n = 4)                                       |
# +-------+------+------------------------------------------------+-----------------+------+--------+-------+-------+
# | Key   | Unit | Name                                           | Group           | Init | Bounds | DICOM | OSIPI |
# +-------+------+------------------------------------------------+-----------------+------+--------+-------+-------+
# | loss  | a.u. | loss value of optimized model                  | Signal          | 1    |        |       |       |
# | pcov  | a.u. | dictionary with covariances of free parameters | Signal          | 1    |        |       |       |
# | popt  | a.u. | dictionary of optimized free parameter values  | Signal          | 1    |        |       |       |
# | psdev | a.u. | dictionary with parameter standard deviations  | Signal          | 1    |        |       |       |
# +-----------------------------------------------------------------------------------------------------------------+
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.module import Module
from dcmri.core.quantity import Qty, quantity_data, update_bounds
from dcmri.functions_utils.fit import train_brute, save_results, read_results, plot_pcov, plot_pvar
from dcmri.functions_inverse import estimate_bat
from dcmri.modules_forward.aorta import Aorta as ForwardModel

options = deepcopy(ForwardModel._options) | {'estimate_bat': {'none', 'ttp', 'custom'}}
default_state = deepcopy(ForwardModel._default_state) | {'estimate_bat': 'custom', 'calibrate': True}

options['bolus'].discard('dual') # Only meaningful for split protocols


class InverseAorta(Module):
    _options = options
    _default_state = default_state

    def _init(self):
        self._forward = ForwardModel()

    def _set(self, state:dict=None):
        self._forward.set(state)

    def _predict(self, p):
        nt = np.size(p['tS'])
        pred = self._forward.run(p)
        return pred['S'][:, :, :nt].reshape(-1)

    def _preproc(self, p):
        # Derive simulation timings
        p[f'tstart'] = p['tS'][0]
        tmax = p['tS'][-1]
        ts = p[f'tS'][1] - p[f'tS'][0]
        p[f'tacq'] = tmax - p[f'tstart'] + 2 * ts

        # Reshape signal if needed
        if p['S'].ndim == 1:
            p['S'] = p['S'].reshape(1, 1, -1)

        # Set calibration signal
        if self._state['calibrate']:
            p['Scal'] = p['S'][..., :p['nb']]
            p['iScal'] = np.arange(p['nb'])

    def pfree(self):
        inputs = self._forward.inputs
        pfree = {p for p in inputs if Qty(p).group=='physiological'}
        pfree |= {'BAT'}
        if not self._state['calibrate']:
            pfree |= {'S0'}
        return {p: Qty(p).bounds for p in pfree}

    def _run(self, p: dict=None, **kwargs) -> dict:
        self._preproc(p)

        # Estimate BAT if needed
        if self._state['estimate_bat'] != 'none':
            p['BAT'] = estimate_bat(p['tS'], p['S'], method=self._state['estimate_bat'])

        # Initialize pfree if needed
        if p['pfree'] is None:
            p['pfree'] = self.pfree() 
        else:
            p['pfree'] = p['pfree'] | {'BAT': Qty('BAT').bounds}
        p['pfree'] = update_bounds(p['pfree'], value=p)

        # Compute inverse
        output = train_brute(self._predict, p['S'], p, p['pfree'], **kwargs)

        return output

    def _inputs(self) -> set:
        inputs = self._forward.inputs
        inputs |= {'tS', 'S', 'pfree'}
        if self._state['calibrate']:
            inputs |= {'nb'}
            inputs -= {'Scal', 'iScal'}
        if self._state['estimate_bat'] != 'none':
            inputs -= {'BAT'}
        inputs -= {'tstart', 'tacq'}
        return inputs  
    
    def _outputs(self) -> set:
        return {'popt', 'psdev', 'pcov', 'loss'}

    def _data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, data: dict=None): 
        p = self._data()
        p |= self._forward.dummy_data()

        pred = self._forward.run(p)
        pfree = {'CO': (10, 300), 'BAT': (-60, 60)}
        
        p |= {
            'tS': pred['tS'],
            'S': pred['S'], 
            'nb': 5,
            'pfree': {k: v for k, v in pfree.items() if k in self._inputs()},
        }
        return p if data is None else p | data

    def recon(self, results:dict=None, data: dict=None):
        data = self.data() if data is None else self.data() | data
        data = self._map_data(data, to='internal')
        results = self._map_results(results, to='internal')
        return self._recon(results, data)

    def _recon(self, results:dict=None, data: dict=None):
        if results is None:
            results = self._run(data)
        p = data | results['popt']
        self._preproc(p)
        return self._forward.run(p)

    def _plot(self, data: dict=None, results:dict=None, xlim:list=None, clim:list=None, fname:str=None, show=True):
        p = data | results['popt']
        self._preproc(p)
        pred = self._forward.run(p)

        if xlim is None: 
            xlim = [pred['tR'][0], pred['tR'][-1]]
        
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Signal Plot
        def plot_data(t, s, ti, si, ax, clr):
            ax.set_title('MRI Signal Prediction')
            for i in range(si.shape[0]):
                for j in range(si.shape[1]):
                    ax.plot(ti / 60, si[i, j, :], marker='o', color=clr[0], alpha=0.5, label='Data')
                    ax.plot(t / 60, s[i, j, :], linestyle='-', color=clr[1], linewidth=3, label='Prediction')                
            ax.set_xlabel('Time (min)')
            ax.set_ylabel('Signal (a.u.)')
            ax.legend()

        plot_data(pred['tS'], pred['S'], p['tS'] + pred['tS'][0], p['S'], ax0, ['lightcoral', 'darkred'])

        # Concentration Plot
        ax1.set_title('Concentration Reconstruction')
        ax1.plot(pred['tC'] / 60, 0 * pred['tC'], color='gray')
        if 'C' in p:
            t, c = p['tC'], p['C'].reshape(1, -1)
            ax1.plot(t / 60, 1000 * c[0], linestyle='-', color='lightcoral', linewidth=5, label='Reference')
        ax1.plot(pred['tC'] / 60, 1000 * pred['C'][0], linestyle='-', color='darkred', linewidth=3, label='Reconstruction')
        ax1.set_xlabel('Time (min)')
        ax1.set_ylabel('Concentration (mM)')
        ax1.legend()

        if fname: 
            plt.savefig(fname)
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