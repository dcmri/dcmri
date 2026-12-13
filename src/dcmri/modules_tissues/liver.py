import numpy as np

from dcmri.core.module import Module
from dcmri.core.quantity import quantity_data
from dcmri.core.sequences import get_sequence
from dcmri.functions_utils import const


def div(a, b):
    if a != 0:
        return a / b if b != 0 else np.inf
    else:
        return a if b != 0 else np.nan


class RelaxivityLiver(Module):
    _options = { 
        'water_exchange': {'F', 'R', 'N'}, 
        'baseline': {'measured', 'literature'},
        't1_relaxation': {None, 'lin'},
        't2_relaxation': {None, 'lin'},
        't2s_relaxation': {None, 'lin', 'quad'},
        'inflow': {'none', 'pool', 'inlet'}
    }
    _default_state = {
        'water_exchange': 'F',
        'baseline': 'literature',
        't1_relaxation': 'lin',
        't2_relaxation': 'lin',
        't2s_relaxation': 'lin',
        'inflow': 'none',
    }
    def _set(self, state, sequence=None):
        # Avoid computing irrelevant weightings
        if sequence is not None:
            props = get_sequence('tissue_params', sequence)
            if 'R1' not in props:
                state = state | {'t1_relaxation': None}
            if 'R2' not in props:
                state = state | {'t2_relaxation': None}           
            if 'R2s' not in props:
                state = state | {'t2s_relaxation': None}
            return state

    def _run(self, i: dict=None) -> dict: 
        wcomps = self._wcomps()
        icomps = ('e', 'h') # indicator compartments
        b0, cm = i['field_strength'], i['agent']

        o = {}

        if wcomps == ('li', ): 
            o['RM'] = [ 
                [1 / i['v_li'], 1 / i['v_li']   ]
            ]
        elif wcomps == ('e', 'h'): 
            o['RM'] = [ 
                [1 / i['v_e_li'],  0           ], 
                [0,             1 / i['v_h']   ] 
            ] 

        if self._state['baseline']=='measured':
            R1b = [i[f"R1_{c}"] for c in wcomps]
        else:
            R1b = [1 / const.T1(b0, c) for c in wcomps]

        if self._state['inflow'] == 'pool':
            o['R1ib'] = [1 / const.T1(b0, 'blood')]
            o['r1i'] = [const.r1(b0, 'blood', cm)]

        if self._state['t1_relaxation']=='lin':
            o['R1b'] = R1b
            o['r1'] = [const.r1(b0, c, cm) for c in icomps]

        if self._state['t2_relaxation']=='lin':
            o['R2b'] = [1 / const.T2(b0, c) for c in wcomps]
            o['r2'] = [const.r2(b0, c, cm) for c in icomps]

        if self._state['t2s_relaxation'] in ['lin', 'quad']:
            o['R2sb'] = 1 / const.T2s(b0, 'arterial blood')
            o['r2s'] = const.r2s(b0, 'tissue', cm)

        if self._state['t2s_relaxation']=='quad':
            o['r2sq'] = const.r2sq(b0, 'tissue', cm)

        return o
    
    def _inputs(self) -> set:
        wcomps = self._wcomps()

        inputs = {'field_strength', 'agent'}
        if wcomps == ('e', 'h'):
            inputs |= {'v_e_li', 'v_h'}
        else:
            inputs |= {'v_li'}
        
        if self._state['baseline']=='measured':
            inputs |= {f"R1_{c}" for c in wcomps}

        return inputs
    
    def _outputs(self) -> set:
        outputs = {'RM'}

        if self._state['t1_relaxation']=='lin':
            outputs |= {'R1b', 'r1'}

        if self._state['t2_relaxation']=='lin':
            outputs |= {'R2b', 'r2'}

        if self._state['t2s_relaxation'] in ['lin', 'quad']:
            outputs |= {'R2sb', 'r2s'}

        if self._state['t2s_relaxation']=='quad':
            outputs |= {'r2sq'}

        if self._state['inflow'] == 'pool':
            outputs |= {'r1i', 'R1ib'}

        return outputs

    def _wcomps(self):
        wex = self._state['water_exchange']
        wcomps = {
            'F': ('li', ),
            'R': ('e', 'h'),
        }[wex.replace('N', 'R')]
        return wcomps 

    def _data(self):
        return quantity_data(self._inputs())
    

class WaterExchangeLiver(Module):
    _options = { 
        'water_exchange': {'F', 'R', 'N'}, 
        'inflow': {'none', 'pool', 'inlet'}
    }
    _default_state = {
        'water_exchange': 'F',
        'inflow': 'none',
    }
    def _run(self, i: dict=None) -> dict: 
        wcomps = self._wcomps()
        o = {}
        o['vw'] = [i[f'v_{w}'] for w in wcomps]
        o['Kw'] = self._PSw(i)
        if self._state['inflow'] in {'pool', 'inlet'}:
            o['Kw'][0,0] = i['F_b_li']
            o['inlets'] = [0]
            o['Fwi'] = [i['F_b_li']]
        return o
    
    def _inputs(self) -> set:
        wcomps = self._wcomps()
        inputs = {f'v_{w}' for w in wcomps}
        inputs |= self._PSw_inputs()
        if self._state['inflow'] in {'pool', 'inlet'}:
            inputs |= {'F_b_li'}
        return inputs
    
    def _outputs(self) -> set:
        outputs = {'vw', 'Kw'}
        if self._state['inflow'] in {'pool', 'inlet'}:
            outputs |= {'inlets', 'Fwi'}
        return outputs

    def _wcomps(self):
        wex = self._state['water_exchange']
        wcomps = {
            'F': ('li', ),
            'R': ('e', 'h'),
        }[wex.replace('N', 'R')]
        return wcomps 

    def _PSw(self, i):
        wcomps = self._wcomps()
        wex = self._state['water_exchange']
        n = len(wcomps)
        K = np.zeros((n, n))
        if wcomps == ('e', 'h'):
            if wex != 'N':
                K[0, 1] = i['PSw']  
                K[1, 0] = i['PSw']
        return K  

    def _PSw_inputs(self):
        wcomps = self._wcomps()
        wex = self._state['water_exchange']
        inputs = set()
        if wcomps == ('e', 'h'):
            if wex != 'N':
                inputs |= {'PSw'}
        return inputs    

    def _data(self):
        return quantity_data(self._inputs())
