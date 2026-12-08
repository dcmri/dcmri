
from copy import deepcopy

import numpy as np

from dcmri.core.module import Module
from dcmri.functions_kinetics.functions_tissue_ls import irf_ls
from dcmri.modules_signal_to_conc import SignalToConc
from dcmri.core.sequences import sequence_channels

options = deepcopy(SignalToConc._options) 
default_state = deepcopy(SignalToConc._default_state) | {'calibrate': True}

class InverseTissueLS(Module):

    options = options
    default_state = default_state

    _all_inputs = {'tstart', 'TD', 'Nph', 'TA', 'r1', 'PA', 'S0', 'r2s', 'nb', 'tacq', 'S', 'Nk0', 'TE', 'NSR', 'R1b', 'dt', 'TP', 'TE1', 'B1corr', 'FA', 'tS', 'TR', 'TE2', 'iz', 'ci', 'r2'}
    _all_outputs = {'C', 'popt', 'loss', 'tC'}

    def __init__(self, imap:dict=None, omap:dict=None, **config):
        self._set(config)
        self._signal_to_conc = SignalToConc(**self.config)
        self.map_io(imap, omap)

    def _preproc(self, p):
        # Reshape signal if needed
        if p['S'].ndim == 1:
            p['S'] = p['S'].reshape(1, 1, -1)

    def _run(self, p: dict=None, tol=1e-2, verbose=None) -> dict:

        C = self._signal_to_conc(p | {'S': p['S'][0,0,:]})

        t = p['dt'] * np.arange(p['ci'].size)
        C = np.interp(t, p['tS'], C['C'])

        irf = irf_ls(p['ci'], C, p['dt'], tol=tol)
        output = {
            'popt': {'irf': irf}, 
            'loss': 0,
            'tC': t, 
            'C': C.reshape(1, -1)
        }
        return output

    def _inputs(self) -> set:
        inputs = self._signal_to_conc.inputs
        inputs |= {'pfree'}
        inputs |= {'tS', 'S', 'dt', 'ci'}
        return inputs  
    
    def _outputs(self) -> set:
        outputs = {'popt', 'loss', 'tC', 'C'}
        return outputs
    
    def _dummy_data(self, data: dict=None): 
        nt = 180
        p = self._default_data()

        n_channels = sequence_channels(self._state['sequence'])
        components = 1
        S = np.ones((n_channels, components, nt))
        S[:, :, :30] = 0
        S += 1

        ci = p['ci'] * np.ones(nt)
        ci[:30] = 0

        p |= {
            'pfree': {'irf': (0, 1)},
            'nb': 5,
            'ci': ci,
            'tS': p['dt'] * np.arange(nt),
            'S': S,
        }
        return self.input_data(p, data)

    def plot(self, data: dict, results: dict=None, xlim:list=None, fname:str=None, show=True):
        # Placeholder
        return