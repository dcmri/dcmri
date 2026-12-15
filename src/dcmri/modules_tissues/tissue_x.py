import numpy as np

from dcmri.core.module import Module
from dcmri.core.quantity import quantity_data
from dcmri.core.sequences import get_sequence
from dcmri.functions_utils import const
import dcmri.functions_kinetics.tissue as pk_tissue


def div(a, b):
    if a != 0:
        return a / b if b != 0 else np.inf
    else:
        return a if b != 0 else np.nan


class KineticsTissueX(Module):
    _options = {
        'kinetics': set(pk_tissue.CONC_PARAMETERS.keys())
    }
    _default_state = {
        'kinetics': '2CX', 
    }
    def _run(self, p):
        H = p['H'] if 'H' in p else 0.45

        if {'v_b'}.issubset(p):
            p['v_p'] = (1 - H) * p['v_b']

        if {'v_e', 'v_p'}.issubset(p):
            p['v_i'] = p['v_e'] - p['v_p']

        elif {'v_p', 'v_i'}.issubset(p):
            p['v_e'] = p['v_p'] + p['v_i']

        if {'v_b', 'v_i'}.issubset(p):
            p['v_c'] = 1 - p['v_b'] - p['v_i']

        if {'v_i', 'v_c'}.issubset(p):
            p['v_ic'] = p['v_i'] + p['v_c']

        if self._state['kinetics'] == '2CX':
            p['v_bi'] = p['v_b'] + p['v_i']
            p['v_c'] = 1 - p['v_bi']
            p['v_bc'] = p['v_b'] + p['v_c']
            p['v_p'] = (1 - H) * p['v_b']
            p['v_e'] = p['v_p'] + p['v_i']
            p['v_ic'] = p['v_i'] + p['v_c']

            p['F_p'] = (1 - H) * p['F_b']
            p['Ktrans'] = div(p['F_p'] * p['PS'], p['F_p'] + p['PS'])
            p['E'] = div(p['PS'], p['F_p'] + p['PS'])

            p['T_p'] = div(p['v_p'], p['F_p'] + p['PS'])
            p['T_b'] = div(p['v_b'], p['F_b'])
            p['T_i'] = div(p['v_i'], p['PS'])
            p['kep'] = div(1, p['T_i'])

        if self._state['kinetics'] == 'HF':
            p['v_bi'] = p['v_b'] + p['v_i']
            p['v_c'] = 1 - p['v_bi']
            p['v_bc'] = p['v_b'] + p['v_c']
            p['v_p'] = (1 - H) * p['v_b']
            p['v_e'] = p['v_p'] + p['v_i']
            p['v_ic'] = p['v_i'] + p['v_c']

            p['Ktrans'] = p['PS']
            p['T_i'] = div(p['v_i'], p['PS'])
            p['kep'] = div(1, p['T_i'])

        if self._state['kinetics'] == '2CU':
            p['v_p'] = (1 - H) * p['v_b']

            p['F_p'] = (1 - H) * p['F_b']
            p['Ktrans'] = div(p['F_p'] * p['PS'], p['F_p'] + p['PS'])
            p['E'] = div(p['PS'], p['F_p'] + p['PS'])

            p['T_p'] = div(p['v_p'], p['F_p'] + p['PS'])
            p['T_b'] = div(p['v_b'], p['F_b'])

        if self._state['kinetics'] == 'HFU':
            p['v_p'] = (1 - H) * p['v_b']
            p['Ktrans'] = p['PS']

        if self._state['kinetics'] == 'WV':
            pass

        if self._state['kinetics'] == 'FX':
            p['F_p'] = (1 - H) * p['F_b']

        if self._state['kinetics'] == 'NX':
            p['T_b'] = div(p['v_b'], p['F_b'])

        if self._state['kinetics'] == 'NXP':
            p['T_b'] = div(p['v_b'], p['F_b'])

        if self._state['kinetics'] == 'U':
            pass

        return p

    def _inputs(self) -> set:
        return set(pk_tissue.CONC_PARAMETERS[self._state['kinetics']])

    def _outputs(self) -> set:
        i = self._inputs()
        o = set()

        if {'v_b'}.issubset(i | o):
            o |= {'v_p'}

        if {'v_e', 'v_p'}.issubset(i | o):
            o |= {'v_i'}

        elif {'v_p', 'v_i'}.issubset(i | o):
            o |= {'v_e'}

        if {'v_b', 'v_i'}.issubset(i | o):
            o |= {'v_c'}

        if {'v_i', 'v_c'}.issubset(i | o):
            o |= {'v_ic'}

        if self._state['kinetics'] == '2CX':
            return o | {'v_bi', 'v_c', 'v_bc', 'v_p', 'v_e', 'v_ic', 
                    'F_p', 'Ktrans', 'E', 
                    'T_p', 'T_b', 'T_i', 'kep'}
        if self._state['kinetics'] == 'HF':
            return o | {'v_bi', 'v_c', 'v_bc', 'v_p', 'v_e', 'v_ic', 
                    'Ktrans', 'T_i', 'kep'}
        if self._state['kinetics'] == '2CU':
            return o | {'v_p', 
                    'F_p', 'Ktrans', 'E', 
                    'T_p', 'T_b'}
        if self._state['kinetics'] == 'HFU':
            return o | {'v_p', 'Ktrans'}
        if self._state['kinetics'] == 'WV':
            return o
        if self._state['kinetics'] == 'FX':
            return o | {'F_p'}
        if self._state['kinetics'] == 'NX':
            return o | {'T_b'}
        if self._state['kinetics'] == 'NXP':
            return o
        if self._state['kinetics'] == 'U':
            return {}

    def _data(self):
        return quantity_data(self._inputs())


class RelaxivityTissueX(Module):
    _options = { 
        'water_exchange': {'FF', 'RF', 'NF', 'FR', 'RR', 'NR', 'FN', 'RN', 'NN'}, 
        'kinetics': {'2CX', 'HF', '2CU', 'HFU', 'WV', 'FX', 'NX', 'NXP', 'U'},
        'baseline': {'measured', 'literature'},
        't1_relaxation': {None, 'lin'},
        't2_relaxation': {None, 'lin'},
        't2s_relaxation': {None, 'lin', 'quad'},
        'inflow': {'none', 'pool', 'inlet'}
    }
    _default_state = {
        'water_exchange': 'FF',
        'kinetics': '2CX',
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

        wcomps = self._wcomps()
        icomps = self._icomps()

        o = {}

        o['RM'] = self._rm(i)

        # Below here is standard
        if self._state['baseline']=='measured':
            R1b = [i[f"R1_{c}"] for c in wcomps]
        else:
            R1b = [1 / const.T1(b0, c) for c in wcomps]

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

        if self._state['inflow'] == 'pool':
            o['R1ib'] = [1 / const.T1(b0, 'blood')]
            o['r1i'] = [const.r1(b0, 'blood', cm)]

        return o


    def _inputs(self) -> set:
        inputs = {'field_strength', 'agent'}
        inputs |= self._rm_inputs()      

        wcomps = self._wcomps()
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


    def _rm(self, i):
        kin = self._state['kinetics']
        wex = self._state['water_exchange'].replace('N','R')

        if wex=='FF':
            if kin in {'2CX', 'HF', '2CU', 'HFU'}:
                return [ 
                    [1 / i['v_ti'], 1 / i['v_ti']]
                ]
            if kin in {'WV', 'FX', 'NX', 'NXP', 'U'}:
                return [
                    [1 / i['v_ti']]
                ]   

        if wex=='RF': 
            if kin in {'2CX', 'HF'}:
                return [ 
                    [1 / i['v_b'],  0                           ],
                    [0,             1 / (i['v_i'] + i['v_c'])   ],
                ]
            if kin in {'2CU', 'HFU'}:
                return [ 
                    [1 / i['v_b'],  0               ],
                    [0,             1 / i['v_ic']   ],
                ]
            if kin in {'WV'}:
                return [ 
                    [1 / (i['v_i'] + i['v_c'])],
                ]
            if kin in {'FX'}:
                # o['RM'] = [ 
                #     [i['v_p'] / i['v_e'] / i['v_b']],
                #     [i['v_i'] / i['v_e'] / i['v_ic']],
                # ]
                return [ 
                    [(1 - i['H']) / i['v_e']    ],
                    [i['P'] / i['v_e']          ], 
                ]
            if kin in {'NX', 'NXP', 'U'}: 
                return [ 
                    [1 / i['v_b']   ],
                    [0              ],
                ]

        if wex=='FR': 
            if kin in {'2CX', 'HF', '2CU', 'HFU'}:
                return [ 
                    [1 / (i['v_b'] + i['v_i']), 1 / (i['v_b'] + i['v_i'])   ],
                    [0,                         0                           ],
                ]                
            if kin in {'WV'}:
                return [ 
                    [1 / i['v_i']   ],
                    [0,             ],
                ]
            if kin in {'FX'}:
                return [ 
                    [1 / i['v_e']   ],
                    [0,             ],
                ]
            if kin in {'NX', 'NXP'}: 
                return [ 
                    [1 / (i['v_b'] + i['v_i'])  ],
                    [0                          ],
                ]   
            if kin in {'U'}:
                return [ 
                    [1 / i['v_bi']  ],
                    [0              ],
                ]  

        if wex=='RR': 
            if kin in {'2CX', 'HF', '2CU', 'HFU'}:
                return [ 
                    [1 / i['v_b'],  0               ],
                    [0,             1 / i['v_i']    ],
                    [0,             0               ]
                ]
            if kin in {'WV'}:
                return [
                    [1 / i['v_i']   ],
                    [0              ]
                ]  
            if kin in {'FX'}:
                return [
                    [(1 - i['H']) / i['v_e']],
                    [1 / i['v_e']           ],
                    [0                      ]
                ] 
            if kin in {'NX', 'NXP', 'U'}:
                return [
                    [1 / i['v_b']   ],
                    [0              ],
                    [0              ]
                ] 
            
        raise ValueError(f"Unknown configuration {wex}, {kin}.")      

    def _rm_inputs(self):
        kin = self._state['kinetics']
        wex = self._state['water_exchange'].replace('N','R')

        if wex=='FF':
            return {'v_ti'} 

        if wex=='RF': 
            if kin in {'2CX', 'HF'}:
                return {'v_b', 'v_i', 'v_c'} 
            if kin in {'2CU', 'HFU'}:
                return {'v_b', 'v_ic'}
            if kin in {'WV'}:
                return {'v_i', 'v_c'} 
            if kin in {'FX'}:
                return {'H', 'P', 'v_e'} 
            if kin in {'NX', 'NXP', 'U'}: 
                return {'v_b'} 

        if wex=='FR': 
            if kin in {'2CX', 'HF', '2CU', 'HFU'}:
                return {'v_b', 'v_i'}                 
            if kin in {'WV'}:
                return {'v_i'} 
            if kin in {'FX'}:
                return {'v_e'} 
            if kin in {'NX', 'NXP'}: 
                return {'v_b', 'v_i'}   
            if kin in {'U'}:
                return {'v_bi'}  

        if wex=='RR': 
            if kin in {'2CX', 'HF', '2CU', 'HFU'}:
                return {'v_b', 'v_i'} 
            if kin in {'WV'}:
                return {'v_i'}   
            if kin in {'FX'}:
                return {'H', 'v_e'} 
            if kin in {'NX', 'NXP', 'U'}:
                return {'v_b'}    

        raise ValueError(f"Unknown configuration {wex}, {kin}.") 

    def _icomps(self):
        kin = self._state['kinetics']

        if kin in {'2CX', 'HF', '2CU', 'HFU'}:
            return ('b', 'i')
        if kin in {'WV'}:
            return ('i', )
        if kin in {'FX'}:
            return ('e', )
        if kin in {'NX', 'NXP', 'U'}:
            return ('b', )

        raise ValueError(f"Unknown configuration {kin}.")     

    def _wcomps(self):
        kin = self._state['kinetics']
        wex = self._state['water_exchange'].replace('N','R')

        if wex=='FF':
            return ('ti', ) 
        if wex=='RF': 
            if kin in {'WV'}:
                return ('ic', )
            return ('b', 'ic')
        if wex=='FR': 
            if kin in {'WV'}:
                return ('i', 'c')
            return ('bi', 'c')
        if wex=='RR': 
            if kin in {'WV'}:
                return ('i', 'c')
            return ('b', 'i', 'c')

        raise ValueError(f"Unknown state {wex}, {kin}.") 

    def _data(self):
        return quantity_data(self._inputs())


class WaterExchangeTissueX(Module):
    _options = { 
        'kinetics': {'2CX', 'HF', '2CU', 'HFU', 'WV', 'FX', 'NX', 'NXP', 'U'},
        'water_exchange': {'FF', 'RF', 'NF', 'FR', 'RR', 'NR', 'FN', 'RN', 'NN'}, 
        'inflow': {'none', 'pool', 'inlet'}
    }
    _default_state = {
        'water_exchange': 'FF',
        'kinetics': '2CX',
        'inflow': 'none',
    }
    def _run(self, i: dict=None) -> dict: 
        wcomps = self._wcomps()
        o = {}
        o['vw'] = [i[f'v_{w}'] for w in wcomps]
        o['Kw'] = self._PSw(i)
        if self._state['inflow'] in {'pool', 'inlet'}:
            if self._state['kinetics'] != 'U':
                o['Kw'][0,0] = i['F_b']
            o['inlets'] = [0]
            o['Fwi'] = [i['F_b']]
        return o

    def _inputs(self) -> set:
        wcomps = self._wcomps()
        inputs = {f'v_{w}' for w in wcomps}
        inputs |= self._PSw_inputs()
        if self._state['inflow'] in {'pool', 'inlet'}:
            inputs |= {'F_b'}
        return inputs
    
    def _outputs(self) -> set:
        outputs = {'vw', 'Kw'}
        if self._state['inflow'] in {'pool', 'inlet'}:
            outputs |= {'inlets', 'Fwi'}
        return outputs

    def _wcomps(self):
        kin = self._state['kinetics']
        wex = self._state['water_exchange'].replace('N','R')
        if wex=='FF':
            return ('ti', ) 
        if wex=='RF': 
            if kin in {'WV'}:
                return ('ic', )
            return ('b', 'ic')
        if wex=='FR': 
            if kin in {'WV'}:
                return ('i', 'c')
            return ('bi', 'c')
        if wex=='RR': 
            if kin in {'WV'}:
                return ('i', 'c')
            return ('b', 'i', 'c')

        raise ValueError(f"Unknown configuration {wex}, {kin}.") 

    def _PSw(self, i):
        wcomps = self._wcomps()
        wex = self._state['water_exchange']
        n = len(wcomps)
        K = np.zeros((n, n))
        if wcomps == ('b', 'ic'):
            if wex[0] != 'N':
                K[0, 1] = i['PSe']
                K[1, 0] = i['PSe']
        elif wcomps in [('i', 'c'), ('bi', 'c')]:
            if wex[1] != 'N':
                K[0, 1] = i['PSc']
                K[1, 0] = i['PSc']       
        elif wcomps == ('b', 'i', 'c'):
            if wex[0] != 'N':
                K[0, 1] = i['PSe'] 
                K[1, 0] = i['PSe']
            if wex[1] != 'N':
                K[1, 2] = i['PSc'] 
                K[2, 1] = i['PSc']
        return K  

    def _PSw_inputs(self):
        wcomps = self._wcomps()
        wex = self._state['water_exchange']
        inputs = set()
        if wcomps == ('b', 'ic'):
            if wex[0] != 'N':
                inputs |= {'PSe'}
        elif wcomps in [('i', 'c'), ('bi', 'c')]:
            if wex[1] != 'N':
                inputs |= {'PSc'}   
        elif wcomps == ('b', 'i', 'c'):
            if wex[0] != 'N':
                inputs |= {'PSe'}
            if wex[1] != 'N':
                inputs |= {'PSc'}  
        return inputs

    def _data(self):
        return quantity_data(self._inputs())
        