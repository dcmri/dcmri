from copy import deepcopy

import numpy as np

from dcmri.core.module import Module, InvalidState
from dcmri.core.quantity import quantity_data
from dcmri.core.sequences import get_sequence
from dcmri.functions_utils import const
from dcmri.functions_kinetics.liver import PARAMETERS


def div(a, b):
    if a != 0:
        return a / b if b != 0 else np.inf
    else:
        return a if b != 0 else np.nan



class KineticsLiver(Module):
    _options = {
        'whole_body': {True, False},
        'kinetics': {k[0] for k in PARAMETERS.keys()},
        'non_stationary': {k[1] for k in PARAMETERS.keys()},  
    }
    _default_state = {
        'whole_body': False,
        'kinetics': '2I-EC', 
        'non_stationary': None,  
    }
    def _set(self, state):
        model = (state['kinetics'], state['non_stationary'])
        if model not in PARAMETERS.keys():
            raise InvalidState('For extracellular tracers the non-stationary configuration is invalid.')
        
    def _inputs(self) -> set:
        liver_model = self._state['kinetics'], self._state['non_stationary']
        inputs = set(PARAMETERS[liver_model])
        if self._state['whole_body']:
            inputs -= {'F_b_li', 'F_p_li'}
            inputs |= {'fCO_li', 'CO', 'vol_li', 'H'}
        return deepcopy(inputs)
    
    def _run(self, p):
        H = p['H'] if 'H' in p else 0.45 # TODO: This needs to be set elsewhere

        if self._state['whole_body']:
            p['F_b_li'] = p['fCO_li'] * p['CO'] / p['vol_li']
            p['F_p_li'] = p['F_b_li'] * (1 - H)

        if {'F_p_li', 'Ei_li', 'Ef_li'}.issubset(p):
            p['ki_e2h'] = div(p['F_p_li'] * p['Ei_li'], 1 - p['Ei_li'])
            p['kf_e2h'] = div(p['F_p_li'] * p['Ef_li'], 1 - p['Ef_li'])

        if {'Ei_li', 'Ef_li'}.issubset(p):
            p['E_li'] = np.mean([p['Ei_li'], p['Ef_li']])

        if {'ki_e2h', 'kf_e2h'}.issubset(p):
            p['k_e2h'] = np.mean([p['ki_e2h'], p['kf_e2h']])
            p['kc_e2h'] = p['kf_e2h'] - p['ki_e2h']

        if {'Ti_h', 'Tf_h'}.issubset(p):
            p['T_h'] = np.mean([p['Ti_h'], p['Tf_h']])
        
        if {'Ti_h', 'Tf_h', 'v_e_li'}.issubset(p):
            v_h = 1 - p['v_e_li'] / (1 - H)
            p['ki_h2b'] = div(v_h, p['Ti_h'])
            p['kf_h2b'] = div(v_h, p['Tf_h'])

        # Dual-inlet models
        if {'F_p_li', 'ffa'}.issubset(p):
            p['F_p_ar'] = p['F_p_li'] * p['ffa']
            p['F_p_pv'] = p['F_p_li'] * (1 - p['ffa'])

        if self._state['kinetics'] in ['1I-EC', '2I-EC']:
            p['T_e_li'] = div(p['v_e_li'], p['F_p_li'])

        if self._state['kinetics'] in ['1I-ICK', '1I-ICK-U']:
            p['E_li'] = div(p['k_e2h'], p['k_e2h'] + p['F_p_li'])
            p['v_h'] = 1 - p['v_e_li']
            p['T_h'] = div(p['v_h'], p['k_h2b'])
            v_e_app = p['v_e_li'] * (1 - p['E_li'])
            p['Ktrans_li'] = p['F_p_li'] * p['E_li']
            p['T_e_li'] = div(v_e_app, p['F_p_li'])
            p['K_e2h'] = div(p['k_e2h'], p['v_e_li'])
            p['K_h2b'] = div(1, p['T_h'])

        # if self._state['kinetics'] in ['1I-ICK', '1I-ICK-U']:
        #     p['Ei_li'] = div(p['ki_e2h'], p['ki_e2h'] + p['F_p_li'])
        #     p['Ef_li'] = div(p['kf_e2h'], p['kf_e2h'] + p['F_p_li'])

        if self._state['kinetics'] in ['1I-IC', '2I-IC']:
            p['Ktrans_li'] = p['E_li'] * p['F_p_li']
            p['k_e2h'] = div(p['F_p_li'] * p['E_li'], 1 - p['E_li'])
            p['T_e_li'] = div(p['v_e_li'], p['F_p_li'] + p['k_e2h'])
            p['K_e2h'] = div(p['k_e2h'], p['v_e_li'])
            p['v_h'] = 1 - p['v_e_li'] / (1 - H)
            p['k_h2b'] = div(p['v_h'], p['T_h']) 
            p['K_h2b'] = div(1, p['T_h'])
            
        if self._state['kinetics'] in ['1I-IC-HF', '1I-IC-D', '2I-IC-HF']:
            p['v_h'] = 1 - p['v_e_li'] / (1 - H)
            p['k_h2b'] = div(p['v_h'], p['T_h']) 
            p['K_h2b'] = div(1, p['T_h'])

        if self._state['kinetics'] in ['1I-IC-HF', '2I-IC-HF']: #, '1I-IC-HFD']:
            p['K_e2h'] = div(p['k_e2h'], p['v_e_li'])
            p['v_h'] = 1 - p['v_e_li'] / (1 - H)
            p['k_h2b'] = div(p['v_h'], p['T_h'])
            p['K_h2b'] = div(1, p['T_h'])

        # if self._state['kinetics'] in ['1I-IC-HFDU']:
        #     p['K_e2h'] = div(p['k_e2h'], p['v_e_li'])
        #     p['v_h'] = 1 - p['v_e_li'] / (1 - H)
            
        if self._state['kinetics'] == '2I-IC-U':
            p['v_h'] = 1 - p['v_e_li'] / (1 - H)
            p['Ktrans_li'] = p['E_li'] * p['F_p_li']
            p['k_e2h'] = div(p['F_p_li'] * p['E_li'], 1 - p['E_li'])
            p['K_e2h'] = div(p['k_e2h'], p['v_e_li'])
            p['T_e_li'] = div(p['v_e_li'], p['F_p_li'] + p['k_e2h'])

        if self._state['kinetics'] in ['2I-EC', '2I-IC', '2I-IC-U']:
            p['F_p_la'] = p['ffa'] * p['F_p_li']
            p['F_p_pv'] = (1 - p['ffa']) * p['F_p_li']

        if {'k_e2h', 'vol_li'}.issubset(p):
            p['CL_p'] = p['k_e2h'] * p['vol_li']

        return p

    def _outputs(self) -> set:
        i = self._inputs()
        o = set()
        if self._state['whole_body']: 
            o |= {'F_b_li', 'F_p_li'}

        if {'F_p_li', 'Ei_li', 'Ef_li'}.issubset(i | o):
            o |= {'ki_e2h', 'kf_e2h'}

        if {'Ei_li', 'Ef_li'}.issubset(i | o):
            o |= {'E_li'}

        if {'ki_e2h', 'kf_e2h'}.issubset(i | o):
            o |= {'k_e2h', 'kc_e2h'}

        if {'Ti_h', 'Tf_h'}.issubset(i | o):
            o |= {'T_h'}
        
        if {'Ti_h', 'Tf_h', 'v_e_li'}.issubset(i | o):
            o |= {'ki_h2b', 'kf_h2b'}

        # Dual-inlet models
        if {'F_p_li', 'ffa'}.issubset(i | o):
            o |= {'F_p_ar', 'F_p_pv'}

        if self._state['kinetics'] in ['1I-EC', '2I-EC']:
            o |= {'T_e_li'}

        if self._state['kinetics'] in ['1I-ICK', '1I-ICK-U']:
            o |= {'E_li', 'v_h', 'T_h', 'Ktrans_li', 'T_e_li', 'K_e2h', 'K_h2b'}

        if self._state['kinetics'] in ['1I-IC', '2I-IC']:
            o |= {'Ktrans_li', 'k_e2h', 'T_e_li', 'K_e2h', 'v_h', 'k_h2b', 'K_h2b'}
            
        if self._state['kinetics'] in ['1I-IC-HF', '1I-IC-D', '2I-IC-HF']:
            o |= {'v_h', 'k_h2b', 'K_h2b'}

        if self._state['kinetics'] in ['1I-IC-HF', '2I-IC-HF']: #, '1I-IC-HFD']:
            o |= {'K_e2h', 'v_h', 'k_h2b', 'K_h2b'}
            
        if self._state['kinetics'] == '2I-IC-U':
            o |= {'v_h', 'Ktrans_li', 'k_e2h', 'K_e2h', 'T_e_li'}

        if self._state['kinetics'] in ['2I-EC', '2I-IC', '2I-IC-U']:
            o |= {'F_p_la', 'F_p_pv'}

        if {'k_e2h', 'vol_li'}.issubset(i | o):
            o |= {'CL_p'}

        return o

    def _data(self):
        return quantity_data(self._inputs())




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
