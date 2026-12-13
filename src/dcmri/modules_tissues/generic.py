from copy import deepcopy
import numpy as np

from dcmri.core.module import Module
from dcmri.core.quantity import quantity_data
from dcmri.core.sequences import get_sequence
from dcmri.functions_utils import const



class RelaxivityGeneric(Module):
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
        b0, cm = i['field_strength'], i['agent']
        nc = len(i['v_t'])
        
        o = {}

        if self._state['water_exchange'] == 'F': 
            o['RM'] = [ 
                [1 / np.sum(i['v_t']) for _ in range(nc)]
            ]
        else: 
            o['RM'] = [
                [1 / i['v_t'][k] if k == j else 0 for j in range(nc)] 
                for k in range(nc)
            ]
       
        if self._state['baseline']=='measured':
            if self._state['water_exchange'] == 'F':
                R1b = [np.sum(np.array(i['v_t']) * np.array(i["R1_t"])) / np.sum(i['v_t'])]
            else:
                R1b = [np.sum(i["R1_t"])]
        else:
            if self._state['water_exchange'] == 'F':
                R1b = [1 / const.T1(b0, 'muscle')]
            else:
                R1b = [1 / const.T1(b0, 'muscle') for _ in range(nc)]

        if self._state['inflow'] == 'pool':
            o['R1ib'] = [1 / const.T1(b0, 'blood')]
            o['r1i'] = [const.r1(b0, 'blood', cm)]

        if self._state['t1_relaxation']=='lin':
            o['R1b'] = R1b
            o['r1'] = [const.r1(b0, 'muscle', cm) for _ in range(nc)]

        if self._state['t2_relaxation']=='lin':
            if self._state['water_exchange'] == 'F':
                o['R2b'] = [1 / const.T2(b0, 'muscle')]
            else:
                o['R2b'] = [1 / const.T2(b0, 'muscle') for _ in range(nc)]
            o['r2'] = [const.r2(b0, 'muscle', cm) for _ in range(nc)]

        if self._state['t2s_relaxation'] in ['lin', 'quad']:
            o['R2sb'] = 1 / const.T2s(b0, 'arterial blood')
            o['r2s'] = const.r2s(b0, 'tissue', cm)

        if self._state['t2s_relaxation']=='quad':
            o['r2sq'] = const.r2sq(b0, 'tissue', cm)

        return o

    def _inputs(self) -> set:
        # v_t and R1_t are lists here
        inputs = {'field_strength', 'agent', 'v_t'}
    
        if self._state['baseline']=='measured':
            inputs |= {"R1_t"}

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

    def _data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self):
        data = self._data()
        data['v_t'] = [data['v_t']]
        if self._state['baseline']=='measured':
            data['R1_t'] = [data['R1_t']]
        return data



class WaterExchangeGeneric(Module):
    _options = { 
        'water_exchange': {'F', 'R', 'N'}, 
        'inflow': {'none', 'pool', 'inlet'}
    }
    _default_state = {
        'water_exchange': 'F',
        'inflow': 'none',
    }
    def _run(self, i: dict=None) -> dict: 
        wex = self._state['water_exchange']
        nc = len(i['v_t'])

        o = {}
        
        if wex == 'R':
            o['vw'] = deepcopy(i['v_t'])
            o['Kw'] = i['PSw'] * (1 - np.eye(nc))
        elif wex == 'N':
            o['vw'] = deepcopy(i['v_t'])
            o['Kw'] = np.zeros((nc, nc))
        elif wex == 'F':
            o['vw'] = [np.sum(i['v_t'])]
            o['Kw'] = np.zeros((1, 1))

        if self._state['inflow'] in {'pool', 'inlet'}:
            o['Kw'][0,0] = i['F_b']
            o['inlets'] = [0]
            o['Fwi'] = [i['F_b']]

        return o
    
    def _inputs(self) -> set:
        inputs = {'v_t'}
        if self._state['water_exchange'] == 'R':
            inputs |= {'PSw'}

        if self._state['inflow'] in {'pool', 'inlet'}:
            inputs |= {'F_b'}

        return inputs

    def _outputs(self) -> set:
        outputs = {'vw', 'Kw'}
        if self._state['inflow'] in {'pool', 'inlet'}:
            outputs |= {'inlets', 'Fwi'}

        return outputs  

    def _data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, data:dict=None):
        p = self._data()
        p['v_t'] = [p['v_t']]
        if data is not None:
            p |= data
        return p




