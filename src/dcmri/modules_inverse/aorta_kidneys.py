# +--------------------------------------------------------------------------------------------------+
# |                            InverseAortaKidneys - all options (n = 21)                            |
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
# | bolus             | double, single                                                  | single     |
# | heartlung         | chain, comp, pfcomp                                             | pfcomp     |
# | organs            | 2cxm, comp                                                      | comp       |
# | kidneys           | 2CF, 2CFU, 2PF, 2PFU, CPF, FN, HF, HFU                          | 2CF        |
# | t1_relaxation_ao  | None, lin                                                       | lin        |
# | t1_relaxation_lk  | None, lin                                                       | lin        |
# | t1_relaxation_rk  | None, lin                                                       | lin        |
# | t2_relaxation_ao  | None, lin                                                       | None       |
# | t2_relaxation_lk  | None, lin                                                       | None       |
# | t2_relaxation_rk  | None, lin                                                       | None       |
# | t2s_relaxation_ao | None, lin, quad                                                 | lin        |
# | t2s_relaxation_lk | None, lin, quad                                                 | lin        |
# | t2s_relaxation_rk | None, lin, quad                                                 | lin        |
# +--------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                         InverseAortaKidneys - all inputs (n = 85)                                                         |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | Key            | Unit       | Name                                                    | Group           | Init       | Bounds         | DICOM | OSIPI     |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | agent          |            | contrast agent generic name                             | Indicator       | gadoterate |                |       |           |
# | bdel           | sec        | delay in a double injection                             | Indicator       | 30         | (-30, 30)      |       |           |
# | dose           | mL/kg      | contrast agent dose                                     | Indicator       | 0.1        | (0, 0.2)       |       |           |
# | dose_1         | mL/kg      | 1st contrast agent dose                                 | Indicator       | 0.1        | (0, 0.2)       |       |           |
# | dose_2         | mL/kg      | 2nd contrast agent dose                                 | Indicator       | 0.1        | (0, 0.2)       |       |           |
# | rate           | mL/s       | injection rate                                          | Indicator       | 1          | (0, 10)        |       |           |
# | rate_1         | mL/s       | 1st injection rate                                      | Indicator       | 1          | (0, 10)        |       |           |
# | rate_2         | mL/s       | 2nd injection rate                                      | Indicator       | 1          | (0, 10)        |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | NSR_ao         |            | noise-to-signal ratio in the aorta                      | Signal          | 0.0        | (0, 100000.0)  |       |           |
# | NSR_lk         |            | noise-to-signal ratio in the left kidney                | Signal          | 0.0        | (0, 100000.0)  |       |           |
# | NSR_rk         |            | noise-to-signal ratio in the right kidney               | Signal          | 0.0        | (0, 100000.0)  |       |           |
# | S0_ao          | a.u.       | signal scaling factor in the aorta                      | Signal          | 1.0        | (0, 5)         |       | Q.MS1.010 |
# | S0_lk          | a.u.       | signal scaling factor in the left kidney                | Signal          | 1.0        | (0, 5)         |       | Q.MS1.010 |
# | S0_rk          | a.u.       | signal scaling factor in the right kidney               | Signal          | 1.0        | (0, 5)         |       | Q.MS1.010 |
# | S_ao           | a.u.       | signal in the aorta                                     | Signal          | 1.0        | (0, 5)         |       |           |
# | S_lk           | a.u.       | signal in the left kidney                               | Signal          | 1.0        | (0, 5)         |       |           |
# | S_rk           | a.u.       | signal in the right kidney                              | Signal          | 1.0        | (0, 5)         |       |           |
# | iStrig_ao      |            | indices of the signal trigger in the aorta              | Signal          | None       |                |       |           |
# | iStrig_lk      |            | indices of the signal trigger in the left kidney        | Signal          | None       |                |       |           |
# | iStrig_rk      |            | indices of the signal trigger in the right kidney       | Signal          | None       |                |       |           |
# | nb             | a.u.       | number of baseline time points                          | Signal          | 1          |                |       |           |
# | pfree          | a.u.       | set of free parameters                                  | Signal          | 1          |                |       |           |
# | tS_ao          | sec        | signal time points in the aorta                         | Signal          | 0.0        |                |       |           |
# | tS_lk          | sec        | signal time points in the left kidney                   | Signal          | 0.0        |                |       |           |
# | tS_rk          | sec        | signal time points in the right kidney                  | Signal          | 0.0        |                |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | FA             | deg        | flip angle                                              | Sequence        | 15         | (0, 180)       |       |           |
# | Nk0            |            | number of acquired phase lines to the center of k-space | Sequence        | 64         | (0, 1000)      |       |           |
# | Nph            |            | number of acquired phase lines in k-space               | Sequence        | 128        | (0, 1000)      |       |           |
# | Nz             |            | number of slices in a multi-slice acquisition           | Sequence        | 64         | (0, 1000)      |       |           |
# | PA             | deg        | preparation Pulse Flip Angle                            | Sequence        | 90         | (0, 180)       |       |           |
# | SA             | deg        | saturation Slab Flip Angle                              | Sequence        | 0          | (0, 180)       |       |           |
# | TA             | sec        | acquisition time                                        | Sequence        | 2.0        | (0, 30)        |       |           |
# | TD             | sec        | prepulse delay                                          | Sequence        | 0.05       | (0, 1)         |       |           |
# | TE             | sec        | echo time                                               | Sequence        | 0.001      | (0, 10)        |       |           |
# | TE1            | sec        | first echo time in a multi-echo sequence                | Sequence        | 0.001      | (0, 1)         |       |           |
# | TE2            | sec        | second echo time in a multi-echo sequence               | Sequence        | 0.005      | (0, 1)         |       |           |
# | TP             | sec        | preparation delay                                       | Sequence        | 0.05       | (0, 1)         |       |           |
# | TR             | sec        | repetition time                                         | Sequence        | 0.005      | (0, 1)         |       |           |
# | field_strength | T          | magnetic field strength                                 | Sequence        | 3          | (0, 20)        |       |           |
# | iz             |            | slice number in a multi-slice acquisition               | Sequence        | 0          | (0, 1000)      |       |           |
# | tacq           | sec        | acquisition duration                                    | Sequence        | 240        | (0, 10000.0)   |       |           |
# | tstart         | sec        | start of the acquisition                                | Sequence        | 0          | (0, 10000.0)   |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | B1corr_ao      |            | B1-correction factor in the aorta                       | Electromagnetic | 1          | (0, 5)         |       |           |
# | B1corr_lk      |            | B1-correction factor in the left kidney                 | Electromagnetic | 1          | (0, 5)         |       |           |
# | B1corr_rk      |            | B1-correction factor in the right kidney                | Electromagnetic | 1          | (0, 5)         |       |           |
# | R1_b           | Hz         | tissue R1 in the blood                                  | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_c           | Hz         | tissue R1 in cells                                      | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_ki          | Hz         | tissue R1 in the kidney                                 | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | R1_u           | Hz         | tissue R1 in tubuli                                     | Electromagnetic | 0.65       | (0, 5)         |       |           |
# | me             | A cm2/mL   | equilibrium magnetization                               | Electromagnetic | 1          | (0, 5)         |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | CO             | mL/sec     | cardiac output                                          | Physiological   | 100        | (0, 500)       |       |           |
# | DRPF           |            | Differential renal plasma flow                          | Physiological   | 0.5        | (0, 1)         |       |           |
# | D_hl           |            | transit time dispersion in the heart and Lungs          | Physiological   | 0.2        | (0.01, 0.99)   |       |           |
# | E_li           |            | extraction fraction in the liver                        | Physiological   | 0.1        | (0.0, 1.0)     |       |           |
# | E_or           |            | extraction fraction in the organs                       | Physiological   | 0.15       | (0, 0.5)       |       |           |
# | FF_lk          |            | filtration fraction in the left kidney                  | Physiological   | 0.1        | (0, 0.5)       |       |           |
# | FF_rk          |            | filtration fraction in the right kidney                 | Physiological   | 0.1        | (0, 0.5)       |       |           |
# | F_u            | mL/sec/cm3 | flow per unit tissue in tubuli                          | Physiological   | 0.005      | (0, 0.05)      |       |           |
# | F_u_lk         | mL/sec/cm3 | flow per unit tissue in tubuli of the left kidney       | Physiological   | 0.005      | (0, 0.05)      |       |           |
# | F_u_rk         | mL/sec/cm3 | flow per unit tissue in tubuli of the right kidney      | Physiological   | 0.005      | (0, 0.05)      |       |           |
# | H              |            | hematocrit                                              | Physiological   | 0.45       | (0, 1)         |       |           |
# | PSw            | mL/sec/cm3 | water permeability-surface area product                 | Physiological   | 0.03       | (0, 100)       |       |           |
# | TF             | sec        | inflow time                                             | Physiological   | 0.5        | (0, 10)        |       |           |
# | T_ar           | sec        | mean transit time in the artery                         | Physiological   | 30         | (0.1, 60)      |       |           |
# | T_b_or         | sec        | mean transit time in blood of the organs                | Physiological   | 20         | (0, 60)        |       |           |
# | T_e_or         | sec        | mean transit time in extracellular space of the organs  | Physiological   | 120        | (0, 800)       |       |           |
# | T_gu           | sec        | mean transit time in the gut                            | Physiological   | 30         | (0.1, 60)      |       |           |
# | T_hl           | sec        | mean transit time in the heart and Lungs                | Physiological   | 10         | (0, 30)        |       |           |
# | T_u_lk         | sec        | mean transit time in tubuli of the left kidney          | Physiological   | 120        | (0, 600)       |       |           |
# | T_u_rk         | sec        | mean transit time in tubuli of the right kidney         | Physiological   | 120        | (0, 600)       |       |           |
# | fCO_ki         |            | fraction of the cardiac output in the kidney            | Physiological   | 0.1        | (0, 0.5)       |       |           |
# | h_u_lk         | Hz         | transit time distribution in tubuli of the left kidney  | Physiological   | 1.0        | (0.1, 60)      |       |           |
# | h_u_rk         | Hz         | transit time distribution in tubuli of the right kidney | Physiological   | 1.0        | (0.1, 60)      |       |           |
# | v_b            | mL/cm3     | volume fraction in the blood                            | Physiological   | 0.1        | (0.001, 0.999) |       |           |
# | v_c            | mL/cm3     | volume fraction in cells                                | Physiological   | 0.6        | (0.001, 0.999) |       |           |
# | v_ki           | mL/cm3     | volume fraction in the kidney                           | Physiological   | 1          | (0, 1)         |       |           |
# | v_p_lk         | mL/cm3     | volume fraction in plasma of the left kidney            | Physiological   | 0.15       | (0, 0.3)       |       |           |
# | v_p_rk         | mL/cm3     | volume fraction in plasma of the right kidney           | Physiological   | 0.15       | (0, 0.3)       |       |           |
# | v_u            | mL/cm3     | volume fraction in tubuli                               | Physiological   | 1          | (0, 1)         |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | dose_tolerance |            | dose tolerance                                          | Hyperparameters | 0.1        |                |       |           |
# | dt             | sec        | pseudo-continuous time step                             | Hyperparameters | 0.5        |                |       |           |
# +----------------+------------+---------------------------------------------------------+-----------------+------------+----------------+-------+-----------+
# | vol_ao         | cm3        | ROI volume in the aorta                                 | Whole-body      | 10         | (0.0, 1000)    |       |           |
# | vol_lk         | cm3        | ROI volume in the left kidney                           | Whole-body      | 150        | (0.0, 1000)    |       |           |
# | vol_rk         | cm3        | ROI volume in the right kidney                          | Whole-body      | 150        | (0.0, 1000)    |       |           |
# | weight         | kg         | body weight                                             | Whole-body      | 70         | (0, 300)       |       |           |
# +-----------------------------------------------------------------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------+
# |                                    InverseAortaKidneys - all outputs (n = 4)                                    |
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
from dcmri.core.quantity import Qty, quantity_data, print_quantities, update_bounds

from dcmri.functions_utils.fit import train_brute, save_results, read_results, plot_pcov, plot_pvar
from dcmri.functions_inverse import estimate_bat

from dcmri.modules_forward.aorta_kidneys import AortaKidneys as ForwardModel
from dcmri.modules_tissues.kidney import KineticsKidneys

options = deepcopy(ForwardModel._options) | {'estimate_bat': {'none', 'ttp', 'custom'}}
options['bolus'].discard('dual') # Only meaningful for split protocols

default_state = deepcopy(ForwardModel._default_state) | {'estimate_bat': 'custom', 'calibrate': True}

ROIS = ['ao', 'lk', 'rk']

class InverseAortaKidneys(Module):
    _options = options
    _default_state = default_state

    quantities = {
        'E_li': {'init': 0.0, 'bounds': (0.0, 1.0), 'name': 'extraction fraction in liver', 'unit': '', 'group': 'physiological', 'dicom_key': None, 'osipi_key': None},
    }
    def _init(self):
        self._dpars = KineticsKidneys().map(smap={'kinetics':'kidneys'}).set({'whole_body':True})
        self._forward = ForwardModel()

    def _set(self, state:dict=None):
        self._dpars.set(state)
        self._forward.set(state)

    def _predict(self, p):
        pred = self._forward.run(p)
        time = tuple([p[f'tS_{roi}'].reshape(-1) for roi in ROIS])
        return tuple([pred[f'S_{roi}'][:, :, :len(time[i])].reshape(-1) for i, roi in enumerate(ROIS)])

    def _preproc(self, p):
        # Derive simulation timings
        p[f'tstart'] = min([p[f'tS_{roi}'][0] for roi in ROIS])
        tmax = max([p[f'tS_{roi}'][-1] for roi in ROIS])
        ts = p[f'tS_ao'][1] - p[f'tS_ao'][0]
        p[f'tacq'] = tmax - p[f'tstart'] + 2 * ts

        # Reshape signal if needed
        for roi in ROIS:
            if p[f'S_{roi}'].ndim == 1:
                p[f'S_{roi}'] = p[f'S_{roi}'].reshape(1, 1, -1)

        # Set calibration signal
        if self._state['calibrate']:
            for roi in ROIS:
                p[f"Scal_{roi}"] = p[f"S_{roi}"][..., :p['nb']]
                p[f'iScal_{roi}'] = np.arange(p['nb'])

        # Trigger signals
        if self._state['trigger']:
            for roi in ROIS:
                if p[f'iStrig_{roi}'] is not None:
                    p[f'tS_{roi}'] = p[f'tS_{roi}'][p[f'iStrig_{roi}']]  
                    p[f'S_{roi}'] = p[f'S_{roi}'][:, :, p[f'iStrig_{roi}']] 

    def pfree(self):
        inputs = self._forward.inputs
        pfree = {p for p in inputs if Qty(p).group=='physiological'}
        pfree |= {'BAT'}
        if not self._state['calibrate']:
            pfree |= {'S0_ao', 'S0_lk', 'S0_rk'}
        pfree -= {'H', 'E_li', 'v_ki'}
        return {p: Qty(p).bounds for p in pfree}

    def _pder(self, p: dict, popt:dict):
        data = p | popt
        p = {k: v for k, v in data.items() if Qty(k).group in ['physiological', 'whole-body']}
        p |= self._dpars.run(p)
        p |= {k: v for k, v in data.items() if Qty(k).name == 'BAT'}
        return p | popt

    def _run(self, p: dict=None, **kwargs) -> dict:
        self._preproc(p) 

        # Estimate BAT if needed
        if self._state['estimate_bat'] != 'none':
            p['BAT'] = estimate_bat(p['tS_ao'], p['S_ao'], method=self._state['estimate_bat'])

        if p['pfree'] is None:
            p['pfree'] = self.pfree() 
        # else:
        #     p['pfree'] = p['pfree'] | {'BAT': Qty('BAT').bounds}
        p['pfree'] = update_bounds(p['pfree'], value=p, all=False)

        # Compute inverse
        signal = tuple([p[f'S_{roi}'].reshape(-1) for roi in ROIS])
        output = train_brute(self._predict, signal, p, p['pfree'], **kwargs)
        output['popt'] = self._pder(p, output['popt'])

        return output

    def _inputs(self) -> set:
        inputs = self._forward.inputs
        inputs |= {'pfree'}
        for roi in ROIS:
            inputs |= {f'tS_{roi}', f'S_{roi}'}
        if self._state['calibrate']:
            inputs |= {'nb'}
            for roi in ROIS:
                inputs -= {f'Scal_{roi}', f'iScal_{roi}'}
        if self._state['estimate_bat'] != 'none':
            inputs -= {'BAT'}
        inputs -= {f'tstart', f'tacq'}
        return inputs  
    
    def _outputs(self) -> set:
        return {'popt', 'psdev', 'pcov', 'loss'}

    def _data(self):
        data = quantity_data(self._inputs())
        data['E_li'] = 0
        return data
    
    def _dummy_data(self, data: dict=None): 
        p = self._data()
        p |= self._forward.dummy_data()

        pred = self._forward.run(p)
        p |= {
            'nb': 5,
            'pfree': {k: v for k, v in {'CO': (10, 300), 'BAT': (-60, 60)}.items() if k in self._inputs()},
        }
        for roi in ROIS:        
            p |= {
                f'tS_{roi}': pred[f'tS_{roi}'],
                f'S_{roi}': pred[f'S_{roi}'], 
            }
        return p if data is None else p | data

    def _plot(self, data: dict=None, results:dict=None, xlim:list=None, fname:str=None, show=True):
        p = data | results['popt']
        
        # Not an input parameter but required by forward model
        if 'BAT' in results['popt']:
            p['BAT'] = results['popt']['BAT']

        self._preproc(p)
        pred = self._forward.run(p)

        if xlim is None: 
            xlim = [pred['tR'][0], pred['tR'][-1]]
        xlim = np.array(xlim) / 60
        
        fig, axes = plt.subplots(3, 2, figsize=(10, 8))
        fig.subplots_adjust(wspace=0.3, hspace=0.4)
        ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = axes
        
        # Plot signals
        ax1.set_title('MRI Signal Prediction')
        def plot_data(t, s, ti, si, ax, clr):
            ax.set(xlabel='Time (min)', ylabel='Signal (a.u.)', xlim=xlim)
            for i in range(si.shape[0]):
                for j in range(si.shape[1]):
                    ax.plot(ti / 60, si[i, j, :], marker='o', color=clr[0], alpha=0.5, label='Data')
                    ax.plot(t / 60, s[i, j, :], linestyle='-', color=clr[1], linewidth=3, label='Prediction')                
            ax.legend()

        plot_data(pred['tS_ao'], pred['S_ao'], pred['tS_ao'][0] + p['tS_ao'], p['S_ao'], ax1, ['lightcoral', 'darkred'])
        plot_data(pred['tS_lk'], pred['S_lk'], pred['tS_lk'][0] + p['tS_lk'], p['S_lk'], ax3, ['cornflowerblue', 'darkblue'])
        plot_data(pred['tS_rk'], pred['S_rk'], pred['tS_rk'][0] + p['tS_rk'], p['S_rk'], ax5, ['cornflowerblue', 'darkblue'])

        # Plot concentrations
        v_b_lk = results['popt']['v_p_lk'] / (1 - results['popt']['H'])
        v_b_rk = results['popt']['v_p_rk'] / (1 - results['popt']['H'])

        ax2.set_title('Concentration') 
        ax2.set(xlabel='Time (min)', ylabel='Concentration (mM)', xlim=xlim)
        ax2.plot(pred['tC'] / 60, 0 * pred['tC'], color='gray')
        ax2.plot(pred['tC'] / 60, 1000 * pred['C_ao'][0], linestyle='-', color='darkred', linewidth=2.0, label='Aorta')
        ax2.plot(pred['tC'] / 60, 1000 * pred['C_lk'][0] / v_b_lk, linestyle='--', color='lightcoral', linewidth=2.0, label='Left Kidney')
        ax2.plot(pred['tC'] / 60, 1000 * pred['C_rk'][0] / v_b_rk, linestyle='-.', color='lightcoral', linewidth=2.0, label='Right Kidney')
        ax2.legend()

        def plot_conc_kidney(C, kid, ax):
            ax.set(xlabel='Time (min)', ylabel=f'{kid} conc (mM)', xlim=xlim)
            ax.plot(pred['tC'] / 60, 0 * pred['tC'], color='gray')
            ax.plot(pred['tC'] / 60, 1000 * C[0], linestyle='-', color='darkred', linewidth=2.0, label='Blood')
            ax.plot(pred['tC'] / 60, 1000 * C[1], linestyle='-', color='darkcyan', linewidth=2.0, label='Tubuli')
            ax.plot(pred['tC'] / 60, 1000 * C.sum(axis=0), linestyle='-', color='darkblue', linewidth=2.0, label='Tissue')
            ax.legend()


        plot_conc_kidney(pred['C_lk'], 'Left kidney', ax4)
        plot_conc_kidney(pred['C_rk'], 'Right kidney', ax6)

        if fname: 
            plt.savefig(fname=fname)
        if show: 
            plt.show()
        else: 
            plt.close(fig)

    def print(self, results, digits=None):
        print_quantities(results['popt'], digits=digits)

    def save(self, results:dict, filepath:str, subj='subject_id', study='study_id'):
        save_results(results, filepath, subj, study)

    def load(self, filepath:str):
        return read_results(filepath)

    def plot_pcov(self, results: dict, fname: str = None, show=True, vmin=-0.025, vmax=0.025):
        plot_pcov(results, fname, show, vmin=vmin, vmax=vmax)

    def plot_pvar(self, results: dict, fname: str = None, xlim: list = None, show=True):
        plot_pvar(s, fname, xlim, show)