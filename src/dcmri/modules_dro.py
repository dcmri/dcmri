from copy import deepcopy

import numpy as np

from dcmri.core.quantity import Qty, quantity_data
from dcmri.core.module import Module
from dcmri.functions_dro.aif import aif_parker
from dcmri.modules_signal import ConcToSignal

PARKER_INPUTS = {
    'dt': 0.1,
    'BAT': 30,
    'H': 0.45, # Estimate - not reported in the original paper

    'agent': 'gadodiamide',
    'dose': 0.2,
    'rate': 3,
    'field_strength': 1.5,
    'vol_ao': 1, # Not reported in the paper - small value assures no dispersion
    'weight': 70, # Not reported in the paper

    # Signal group
    'NSR': 0, # Not known so let's ignore the effect
    'S0': 100, # Not know but can be arbitrarily chosen

    # Sequence group
    'FA': 20,
    'Nk0': 64, # CHECK
    'Nph': 128, # CHECK
    'TE': 0.00082,
    'TR': 0.004,
    'tacq': 375,
    'tstart': 0,

    # Electromagnetic group
    'R1_b': 1 / 1.441, # T1 blood at 1.5T
    'R2s_b': 1 / 0.2,
    'r1': 4.3 * 1e3, # r1 of gadodiamide
    'r2s': 10 * 1e3,
}

PARKER_OUTPUTS = {
    'agent': 'gadodiamide',
    'dose': 0.2,
    'rate': 3,
    'field_strength': 1.5,
    'vol_ao': 1, # Not reported in the paper - small value assures no dispersion
    'weight': 70, # Not reported in the paper
}

class Parker(Module):
    def _init(self):
        self._conc2sig = ConcToSignal()

    def _set(self, state:dict=None):
        self._conc2sig.set(state)

    def _run(self, data: dict=None, **kwargs) -> dict:
        # --- Initialise with values from the paper
        p = deepcopy(PARKER_INPUTS | PARKER_OUTPUTS)

        # --- Override any user-defined inputs
        p |= data

        # --- Compute plasma concentration
        t = np.arange(0, p['tacq'] + p['dt'], p['dt'])
        cp = aif_parker(t, BAT=p['BAT'])

        # --- Convert to blood concentration
        cb = (1 - p['H']) * cp 

        # --- Compute signals
        p |= {'tC': t, 'C': cb, 'R1b': p['R1_b'], 'R2sb':p['R2s_b']}
        p |= self._conc2sig.run(p)
        
        return p 

    def _inputs(self) -> set:
        return set(PARKER_INPUTS.keys())

    def _outputs(self) -> set:
        outputs = set(PARKER_INPUTS.keys()) 
        outputs |= set(PARKER_OUTPUTS.keys()) 
        outputs |= {'tC', 'C'}
        outputs |= self._conc2sig.outputs   
        return outputs  

    def _default_data(self):
        return quantity_data(self._inputs()) 

    def _dummy_data(self, data: dict=None): 
        p = self._default_data()
        return p if data is None else p | data