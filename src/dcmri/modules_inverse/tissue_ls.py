
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.quantity import Qty, quantity_data
from dcmri.core.sequences import sequence_channels, sequence_repetition_time
from dcmri.core.module import Module
from dcmri.functions_utils.fit import save_results, read_results, plot_pcov, plot_pvar
from dcmri.functions_kinetics.functions_tissue_ls import irf_ls
from dcmri.modules_signal_to_conc import SignalToConc


options = deepcopy(SignalToConc._options) | {'aif': {'fixed', 'measured'}}
default_state = deepcopy(SignalToConc._default_state) | {'aif': 'fixed', 'calibrate': True}

class InverseTissueLS(Module):
    _options = options
    _default_state = default_state

    def _init(self):
        self._sig2conc = SignalToConc()

    def _preproc(self, p):
        # Reshape signal if needed
        if p['S'].ndim == 1:
            p['S'] = p['S'].reshape(1, 1, -1)

        # Derive input concentrations
        if self._state['aif'] == 'measured':
            tr = sequence_repetition_time(self._state['sequence'], p)
            tmax = max(p['tS_ar']) + 2 * (tr + p['dt'])
            t = np.arange(0, tmax, p['dt'])
            c_ar = self._sig2conc.run(p | {'S': p['S_ar'], 'R1b': p['R1_b']})['C']
            p['c_ar'] = np.interp(t, p['tS_ar'], c_ar) 

    def _run(self, p: dict=None, tol=1e-2, verbose=None) -> dict:
        t = p['dt'] * np.arange(p['c_ar'].size)
        C = self._sig2conc.run(p | {'S': p['S'][0,0,:]})['C']
        C = np.interp(t, p['tS'], C)

        irf = irf_ls(p['c_ar'], C, p['dt'], tol=tol)
        output = {
            'popt': {'irf': irf}, 
            'loss': 0,
            'tC': t, 
            'C': C.reshape(1, -1)
        }
        return p | output

    def _inputs(self) -> set:
        inputs = self._sig2conc.inputs
        inputs |= {'pfree', 'tS', 'S', 'dt', 'c_ar'}
        if self._state['aif'] == 'measured':
            inputs |= {'tS_ar', 'S_ar', 'R1_b'}
            inputs -= {'c_ar'}
        return inputs  
    
    def _outputs(self) -> set:
        outputs = {'popt', 'loss', 'tC', 'C'}
        if self._state['aif'] == 'measured':
            outputs |= {'c_ar'}
        return outputs

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, data: dict=None): 
        nt = 180
        p = self._default_data()

        n_channels = sequence_channels(self._state['sequence'])
        components = 1
        S = np.ones((n_channels, components, nt))
        S[:, :, :30] = 0
        S += 1

        ci = p['c_ar'] * np.ones(nt)
        ci[:30] = 0

        p |= {
            'pfree': {'irf': (0, 1)},
            'nb': 5,
            'c_ar': ci,
            'tS': p['dt'] * np.arange(nt),
            'S': S,
        }
        return p if data is None else p | data

    def _plot(self, results:dict=None, data: dict=None, xlim:list=None, fname:str=None, show=True):
        return # placeholder

    def save(self, result:dict, filepath:str, subj='subject_id', study='study_id'):
        save_results(result, filepath, subj, study)

    def load(self, filepath:str):
        return read_results(filepath)

    def plot_pcov(self, result: dict, fname: str = None, show=True, vmin=-0.025, vmax=0.025):
        plot_pcov(result, fname, show, vmin, vmax)

    def plot_pvar(self, result: dict, fname: str = None, xlim: list = None, show=True):
        plot_pvar(result, fname, xlim, show)
