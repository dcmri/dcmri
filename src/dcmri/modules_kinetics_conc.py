import numpy as np

from dcmri.core.module import Module, InvalidState
from dcmri.core.quantity import quantity_data
from dcmri.functions_kinetics.functions_blocks import flux_plug
from dcmri.functions_dro.functions_aif import aif_tristan_rat
from dcmri.modules_kinetics_flux import FluxAorta
import dcmri.functions_kinetics.functions_kidney as pk_kidney
import dcmri.functions_kinetics.functions_tissue as pk_tissue
import dcmri.functions_kinetics.functions_liver as pk_liver
import dcmri.functions_kinetics.functions_blocks as blocks
import dcmri.functions_kinetics.functions_tissue_ls as pk_ls

    
class Conc(Module):
    """Concentration in a generic building block.
    """
    _options = {
        'block': set(blocks.CONC_PARAMETERS.keys()),
    }
    _default_state = {
        'block': 'comp',
    }
    def _inputs(self) -> set:
        return set(blocks.CONC_PARAMETERS[self._state['block']])
    
    def _outputs(self) -> set:
        return {'C'}
    
    def _run(self, data: dict=None) -> dict:
        model_func = getattr(blocks, f"conc_{self._state['block']}")
        return {'C': model_func(**data)}

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nt=5, nc=2):
        data = self._default_data()
        data['J'] = np.ones(nt)
        data['h'] = [1]
        data['TT'] = [0, 1]
        if self._state['block'] in ['bicomp', '2cxm']:
            data['T'] = [1, 1]
        if self._state['block'] == 'ncomp':
            data['T'] = np.ones(nc)
            data['J'] = np.ones((nc, nt))
            data['E'] = np.ones((nc, nc))
        if self._state['block'] == 'nscomp':
            data['T'] = np.ones(nt)
        return data


class ConcAorta(Module):
    """Whole-body model for indicator concentration in the aorta.

    Args:
        heartlung (str, optional): Model for the heart-lung system. 
        organs (str, optional): Model for the systemic organs. 
        **params: override parameter defaults.
    """
    _options = FluxAorta._options
    _default_state = FluxAorta._default_state

    def _init(self):
        self._flux = FluxAorta()
        self._conc = Conc().map(
            imap = {'T':'T_ao', 'J': 'J_ao'}
        ).set({'block':'plug'})

    def _set(self, state):
        self._flux.set(state)
        self._conc.set(state)
        
    def _inputs(self) -> set:
        inputs = {'vol_ao', 'CO'}
        inputs |= self._flux.inputs
        inputs |= self._conc.inputs 
        return inputs
    
    def _outputs(self) -> set:
        return {'tC', 'F_b_ao', 'ci_ao', 'C_ao'}
    
    def _run(self, data: dict=None):
        v_a = 1 # assume no partial volume effect: v_a = 1mL/cm3
        data['T_ao'] = v_a * data['vol_ao'] / data['CO']
        data |= self._flux.run(data)
        data |= self._conc.run(data) 
        return {
            'tC': data['tC'], 
            'F_b_ao': data['CO'] / data['vol_ao'], 
            'ci_ao': data['J_ao'].reshape(1, -1) / data['CO'],  # (nc, nt)
            'C_ao': data['C'].reshape(1, -1) / data['vol_ao'],                                     # (nc, nt)
        }

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self):
        data = self._default_data()
        data |= self._flux.dummy_data()
        return data
    
# +--------------------------------------------------------------------------------------------------+
# |                                 ConcLiver - all configs (n = 2)                                  |
# +----------------+-----------------------------------------------------------------------+---------+
# | Key            | Values                                                                | Default |
# +----------------+-----------------------------------------------------------------------+---------+
# | kinetics       | 1I-EC, 1I-EC-HF, 1I-IC, 1I-IC-HF, 1I-IC-U, 2I-EC, 2I-EC-HF, 2I-IC,    | 2I-EC   |
# |                | 2I-IC-HF, 2I-IC-U                                                     |         |
# | non_stationary | E, None, U, UE                                                        | None    |
# +--------------------------------------------------------------------------------------------------+


# +-----------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                           ConcLiver - all inputs (n = 14)                                                           |
# +--------+------------+----------------------------------------------------------------------+-----------------+-------+--------------+-------+-------+
# | Key    | Unit       | Name                                                                 | Group           | Init  | Bounds       | DICOM | OSIPI |
# +--------+------------+----------------------------------------------------------------------+-----------------+-------+--------------+-------+-------+
# | ci_li  | mmol/mL    | inlet concentration in the liver                                     | Indicator       | 0.005 |              |       |       |
# +--------+------------+----------------------------------------------------------------------+-----------------+-------+--------------+-------+-------+
# | E_li   |            | extraction fraction in the liver                                     | Physiological   | 0.1   | (0.0, 1.0)   |       |       |
# | Ef_li  |            | final extraction fraction in the liver                               | Physiological   | 0.1   | (0.0, 1.0)   |       |       |
# | Ei_li  |            | initial extraction fraction in the liver                             | Physiological   | 0.1   | (0.0, 1.0)   |       |       |
# | F_p_li | mL/sec/cm3 | flow per unit tissue in plasma of the liver                          | Physiological   | 0.01  | (0, 0.05)    |       |       |
# | T_h    | sec        | mean transit time in hepatocytes                                     | Physiological   | 1800  | (600, 36000) |       |       |
# | Tf_h   | sec        | final mean transit time in hepatocytes                               | Physiological   | 1800  | (600, 36000) |       |       |
# | Ti_h   | sec        | initial mean transit time in hepatocytes                             | Physiological   | 1800  | (600, 36000) |       |       |
# | ffa    |            | arterial flow fraction                                               | Physiological   | 0.2   | (0, 1)       |       |       |
# | k_e2h  | mL/sec/cm3 | tissue transfer rate from extracellular space to hepatocytes         | Physiological   | 0.003 | (0.0, 0.1)   |       |       |
# | kf_e2h | mL/sec/cm3 | final tissue transfer rate from extracellular space to hepatocytes   | Physiological   | 0.003 | (0.0, 0.1)   |       |       |
# | ki_e2h | mL/sec/cm3 | initial tissue transfer rate from extracellular space to hepatocytes | Physiological   | 0.003 | (0.0, 0.1)   |       |       |
# | v_e_li | mL/cm3     | volume fraction in extracellular space of the liver                  | Physiological   | 0.3   | (0.01, 0.6)  |       |       |
# +--------+------------+----------------------------------------------------------------------+-----------------+-------+--------------+-------+-------+
# | dt     | sec        | pseudo-continuous time step                                          | Hyperparameters | 0.5   |              |       |       |
# +-----------------------------------------------------------------------------------------------------------------------------------------------------+

# +--------------------------------------------------------------------------------------------------------------+
# |                                       ConcLiver - all outputs (n = 3)                                        |
# +-------+----------+----------------------------------------+-----------------+-------+--------+-------+-------+
# | Key   | Unit     | Name                                   | Group           | Init  | Bounds | DICOM | OSIPI |
# +-------+----------+----------------------------------------+-----------------+-------+--------+-------+-------+
# | C_li  | mmol/cm3 | tissue concentration in the liver      | Indicator       | 0.005 | (0, 1) |       |       |
# | ci_li | mmol/mL  | inlet concentration in the liver       | Indicator       | 0.005 |        |       |       |
# | tC_li | sec      | concentration time points in the liver | Indicator       | 0.0   |        |       |       |
# +--------------------------------------------------------------------------------------------------------------+


class ConcLiver(Module):
    """
    Concentration in liver tissue.
    """
    _options = {
        'kinetics': {k[0] for k in pk_liver.PARAMETERS.keys()},
        'non_stationary': {k[1] for k in pk_liver.PARAMETERS.keys()},
        'input': {'measured', 'tristan_rat'}
    }
    _default_state = {
        'kinetics': '2I-EC', 
        'non_stationary': None,
        'input': 'measured',
    }
    def _set(self, state):
        model = (state['kinetics'], state['non_stationary'])
        if model not in pk_liver.PARAMETERS.keys():
            raise InvalidState('For extracellular tracers the non-stationary configuration is invalid.')
        
        if state['input'] == 'tristan_rat':
            if '2I' in state['kinetics']:
                raise InvalidState('The tristan_rat input is single-inlet.')
            
    def _inputs(self) -> set:
        model = (self._state['kinetics'], self._state['non_stationary'])
        inputs = set(pk_liver.PARAMETERS[model])
        inputs |= {'dt'}
        if self._state['input'] == 'measured':
            inputs |= {'ci_li'}
        else:
            inputs |= {'tmax', 'BAT', 'duration', 'k_e2h'}
        return inputs 

    def _outputs(self) -> set:
        return {'tC_li', 'C_li', 'ci_li'}
    
    def _run(self, data: dict=None):
        # Model parameters and function
        kin, ns = self._state['kinetics'], self._state['non_stationary']
        params = {k: v for k, v in data.items() if k in pk_liver.PARAMETERS[kin, ns]}

        func = 'conc_liver_' + kin.lower().replace('-', '_')
        if ns != None:
            func += '_ns' + ns.lower()    
        liver_conc = getattr(pk_liver, func)
        
        # Input function
        if self._state['input'] == 'tristan_rat':
            tC_li = np.arange(0, data['tmax'], data['dt'])
            # This replicates the old behaviour
            # data['ci_li'] = aif_tristan_rat(tC_li, BAT=data['BAT'], duration=data['duration'])
            # Update:
            data['ci_li'] = aif_tristan_rat(tC_li, BAT=data['BAT'], duration=data['duration'], k_e2h=data['k_e2h'])
            C_li = liver_conc(data['ci_li'], **params)
        else:
            C_li = liver_conc(data['ci_li'], **params)
            tC_li = data['dt'] * np.arange(C_li.shape[1])

        # Return dual or single inlet input
        if '2I' in kin:
            ci = data['ffa'] * data['ci_li'][0] + (1 - data['ffa']) * data['ci_li'][1]
        else:
            ci = data['ci_li']

        return {'tC_li': tC_li, 'C_li': C_li, 'ci_li': ci}

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, nt=5):
        data = self._default_data()
        ci = np.ones(nt)
        data['ci_li'] = ci if '1I' in self._state['kinetics'] else (ci, ci)
        return data


class ConcAortaLiver(Module):
    """Concentration in aorta and liver.
    """
    _options = {
        'bolus': FluxAorta._options['bolus'],
        'heartlung': FluxAorta._options['heartlung'] ,
        'organs': FluxAorta._options['organs'],
        'lagut': {'pass', 'comp', 'plucom'},
        'liver': {k for k in ConcLiver._options['kinetics'] if '1I' in k}, # {'1I-EC', '1I-IC'}, 
        'non_stationary': ConcLiver._options['non_stationary'],
    }
    _default_state = {
        'bolus': 'single',
        'heartlung': 'pfcomp',
        'organs': 'comp', 
        'lagut': 'comp',
        'liver': '1I-EC',
        'non_stationary': None,
    }
    def _init(self):
        self._flux_aorta = FluxAorta()
        self._conc_liver = ConcLiver()

    def _set(self, state):
        self._flux_aorta.set(state | {'liver': 'comp'})
        self._conc_liver.set(state | {'kinetics': state['liver']})

    def _outputs(self) -> set:
        outputs = self._flux_aorta.outputs
        for roi in ['ao', 'li']:
            outputs |= {f'F_b_{roi}', f'ci_{roi}', f'C_{roi}'}
        return outputs

    def _inputs(self) -> set:
        inputs = {'CO', 'H', 'vol_ao'}
        inputs |= self._flux_aorta.inputs
        inputs |= self._conc_liver.inputs
        if self._state['heartlung'] is not None:
            inputs |= {'fCO_li', 'E_ki', 'vol_li'}
            inputs -= {'vr_li', 'vr_or', 'T_e_li', 'F_p_li', 'ci_li'}
        return inputs

    def _run(self, data: dict=None):
        if self._state['heartlung'] is not None:
            
            # Liver extraction fraction
            Fp = data['fCO_li'] * data['CO'] * (1 - data['H']) / data['vol_li']
            El = self.deriv('E_li', data | {'F_p_li': Fp})    
            
            # Compute aorta flux
            data |= {
                'vr_li': data['fCO_li'] * (1 - El),
                'vr_or': (1 - data['fCO_li']) * (1 - data['E_ki']),

                # We need the MTT of the particles that pass, so divide 
                # by Fp instead of (k_e2h + Fp)
                'T_e_li': data['v_e_li'] / Fp,

                # Extra outputs - not required by flux_aorta
                'F_p_li': Fp,
                'F_b_li': Fp / (1 - data['H']),
            }

        data |= self._flux_aorta.run(data)
   
        # Compute liver concentrations
        Ji_li = data['J_lag']
        data['ci_li'] = Ji_li / data['CO'] / (1 - data['H'])

        data |= self._conc_liver.run(data)

        # Build output
        C_a = data['J_ao'].reshape(1, -1) / data['CO']

        data |= {
            'F_b_ao': data['CO'] / data['vol_ao'],
            'ci_ao': C_a,
            'C_ao': C_a, 
            'ci_li': Ji_li.reshape(1, -1) / data['CO'],
        } 
        return data

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self):
        data = self._default_data()
        data |= self._flux_aorta.dummy_data()
        return data

    def deriv(self, parameter, data): # Helper - not very elegant but works ok
        if parameter=='E_li':
            if 'EC' in self._state['liver']:
                return 0
            
            if 'HF' in self._state['liver']:
                if self._state['non_stationary'] in ['U', 'UE']:
                    t = np.arange(0, data['tmax'], data['dt'])
                    k_e2h = data['ki_e2h'] + (data['kf_e2h'] - data['ki_e2h']) * t / t.max()
                else:
                    k_e2h = data['k_e2h']
                return k_e2h / (k_e2h + data['F_p_li'])
            
            if self._state['non_stationary'] in [None, 'E']:
                if 'E_li' in data:
                    return data['E_li']
            
            if 'ICK' in self._state['liver']:
                if self._state['non_stationary'] in ['U', 'UE']:
                    t = np.arange(0, data['tmax'], data['dt'])
                    k_e2h = data['ki_e2h'] + (data['kf_e2h'] - data['ki_e2h']) * t / t.max()
                else:
                    k_e2h = data['k_e2h']
                return k_e2h / (k_e2h + data['F_p_li'])

            t = np.arange(0, data['tmax'], data['dt'])
            return data['Ei_li'] + (data['Ef_li'] - data['Ei_li']) * t / t.max()


class ConcAortaPortalLiver(Module):
    """Concentration in aorta, portal vein, liver artery and liver.
    """
    _options = {k:v for k, v in ConcAortaLiver._options.items() if k != 'lagut'}
    _default_state = {k:v for k, v in ConcAortaLiver._default_state.items() if k != 'lagut'}

    def _init(self):
        self._conc_aol = ConcAortaLiver().set({'lagut':'plucom'})

    def _set(self, state):
        self._conc_aol.set(state)

    def _outputs(self) -> set:
        outputs = self._conc_aol.outputs
        for roi in ['la', 'pv']:
            outputs |= {f'F_b_{roi}', f'ci_{roi}', f'C_{roi}'}
        return outputs

    def _inputs(self) -> set:
        return {'vol_pv', 'vol_la'} | self._conc_aol.inputs
        
    def _run(self, data: dict=None):
        data |= self._conc_aol.run(data)

        fCO_la = data['ffa'] * data['fCO_li']
        fCO_pv = (1 - data['ffa']) * data['fCO_li']

        C_la = data['J_la'].reshape(1, -1) / data['CO']
        C_pv = data['J_pv'].reshape(1, -1) / data['CO']

        data |= {
            'F_b_la': fCO_la * data['CO'] / data['vol_la'],
            'ci_la': data['J_ao'].reshape(1, -1) / data['CO'],
            'C_la': C_la,
            
            'F_b_pv': fCO_pv * data['CO'] / data['vol_pv'],
            'ci_pv': data['J_ao'].reshape(1, -1) / data['CO'],
            'C_pv': C_pv,
        }              
        return data

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self):
        data = self._default_data()
        data |= self._conc_aol.dummy_data()
        return data



class ConcKidney(Module):
    """Concentration in kidney tissue.
    """
    _options = {
        'kinetics': set(pk_kidney.PARAMETERS.keys()),
    }
    _default_state = {
        'kinetics': '2CF',
    }
    def _inputs(self) -> set:
        imap = {'F_p':'F_p_ki', 'v_p': 'v_p_ki', 'D_p': 'D_p_ki'}
        inputs = {imap.get(i, i) for i in pk_kidney.PARAMETERS[self._state['kinetics']]}
        inputs |= {'c_ar', 'T_ar', 'dt'}
        return inputs
    
    def _outputs(self) -> set:
        return {'tC_ki', 'C_ki', 'ci_ki', 'F_u'}
    
    def _run(self, data: dict=None):
        func = 'conc_kidney_' + self._state['kinetics'].lower()   
        kidney_conc = getattr(pk_kidney, func)

        imap = {'F_p_ki':'F_p', 'v_p_ki': 'v_p', 'D_p_ki': 'D_p'}
        pk = {imap.get(k, k): v for k, v in data.items() if k not in ['c_ar', 'T_ar']} 

        ci_k = flux_plug(data['c_ar'], T=data['T_ar'], dt=data['dt'])
        C_ki = kidney_conc(ci_k, **pk)
        tC_ki = data['dt'] * np.arange(C_ki.shape[1])

        results = {'tC_ki':tC_ki, 'ci_ki':ci_k, 'C_ki':C_ki}
        results['F_u'] = data['F_u'] if 'F_u' in data else data['FF'] * data['F_p_ki']

        return results

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, nt=5):
        data = self._default_data()
        data['T_ar'] = 2
        data['c_ar'] *= np.ones(nt)
        return data


class ConcAortaKidneys(Module):
    """Concentration in aorta and both kidneys.
    """
    _options = {
        'bolus': FluxAorta._options['bolus'],
        'bolus_dispersion': FluxAorta._options['bolus_dispersion'],
        'heartlung': FluxAorta._options['heartlung'],
        'organs': FluxAorta._options['organs'],
        'kidneys': ConcKidney._options['kinetics'],
        'veins': FluxAorta._options['veins'],
    }
    _default_state = {
        'bolus': FluxAorta._default_state['bolus'],
        'bolus_dispersion': FluxAorta._default_state['bolus_dispersion'],
        'heartlung': 'pfcomp', 
        'organs': 'comp', 
        'kidneys': '2CF',
        'veins': None,
    }
    def _init(self):
        self._flux_aorta = FluxAorta()
        self._conc_lk = ConcKidney().map(
            imap={'T_ar':'T_lka', 'F_p_ki':'F_p_lk', 'v_p_ki':'v_p_lk', 'D_p_ki':'D_p_lk', 'F_u':'F_u_lk', 'FF':'FF_lk', 'T_u':'T_u_lk', 'h_u':'h_u_lk'}
        )
        self._conc_rk = ConcKidney().map(
            imap={'T_ar':'T_rka', 'F_p_ki':'F_p_rk', 'v_p_ki':'v_p_rk', 'D_p_ki':'D_p_rk', 'F_u':'F_u_rk', 'FF':'FF_rk', 'T_u':'T_u_rk', 'h_u':'h_u_rk'}
        )
    def _set(self, state):
        kidney_vasc = pk_kidney.VASCULAR_MODEL[state['kidneys']]
        self._flux_aorta.set(state | {'kidneys': kidney_vasc})

        kidney_state = state | {'kinetics': state['kidneys']}
        self._conc_lk.set(kidney_state)
        self._conc_rk.set(kidney_state)

    def _inputs(self) -> set:
        inputs = {'H', 'fCO_ki', 'DRPF', 'CO', 'vol_ao'}
        inputs |= self._conc_lk.inputs
        inputs |= self._conc_rk.inputs
        inputs |= self._flux_aorta.inputs
        inputs |= {'E_li', 'vol_lk', 'vol_rk'}
        inputs -= {'c_ar', 'F_p_lk', 'T_p_lk', 'vr_lk', 'F_p_rk', 'T_p_rk', 'vr_rk', 'vr_or'}
        return inputs

    def _outputs(self) -> set:
        outputs = self._flux_aorta.outputs
        outputs |= {'F_u_lk', 'F_u_rk'}
        for roi in ['ao', 'lk', 'rk']:
            outputs |= {f'F_b_{roi}', f'ci_{roi}', f'C_{roi}'}
        return outputs
    
    def _run(self, data: dict=None):
        # Derived parameters
        fco_lk = data['fCO_ki'] * data['DRPF']
        fco_rk = data['fCO_ki'] * (1 - data['DRPF'])
        
        Fp_lk = fco_lk * data['CO'] * (1 - data['H']) / data['vol_lk']
        Fp_rk = fco_rk * data['CO'] * (1 - data['H']) / data['vol_rk']

        FF_lk = data['F_u_lk'] / Fp_lk if 'HF' in self._state['kidneys'] else data['FF_lk']
        FF_rk = data['F_u_rk'] / Fp_rk if 'HF' in self._state['kidneys'] else data['FF_rk']

        E_lk = FF_lk / (1 + FF_lk) 
        E_rk = FF_rk / (1 + FF_rk)

        Fu_lk = data['F_u_lk'] if 'HF' in self._state['kidneys'] else FF_lk * Fp_lk
        Fu_rk = data['F_u_rk'] if 'HF' in self._state['kidneys'] else FF_rk * Fp_rk

        T_p_lk = data['v_p_lk'] / Fp_lk
        T_p_rk = data['v_p_rk'] / Fp_rk

        # Extend data dictionary
        data |= {
            'F_u_lk': Fu_lk, # This is not great to output variables that can also be inputs. Move to separate pder module
            'F_u_rk': Fu_rk,
            'F_p_lk': Fp_lk,
            'F_p_rk': Fp_rk,
            'T_p_lk': T_p_lk,
            'T_p_rk': T_p_rk,
            'vr_lk': fco_lk * (1 - E_lk),
            'vr_rk': fco_rk * (1 - E_rk),
            'vr_or': (1 - data['fCO_ki']) * (1 - data['E_li']),
        }
        # Aorta flux
        data |= self._flux_aorta.run(data)

        # Kidney concentration
        cb = data['J_ao'] / data['CO']
        data['c_ar'] = cb / (1 - data['H'])
        lk = self._conc_lk.run(data)
        rk = self._conc_rk.run(data)

        # Save output
        C_a = data['J_ao'].reshape(1, -1) / data['CO']

        data |= {
            'F_b_ao': data['CO'] / data['vol_ao'],
            'ci_ao': C_a,
            'C_ao': C_a, 
            
            'F_b_lk': fco_lk * data['CO'] / data['vol_lk'],
            'ci_lk': cb.reshape(1, -1),
            'C_lk': lk['C_ki'], 
            
            'F_b_rk': fco_rk * data['CO'] / data['vol_rk'],
            'ci_rk': cb.reshape(1, -1),
            'C_rk': rk['C_ki'],
        }
        return data

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self):
        data = self._default_data()
        data |= self._flux_aorta.dummy_data()
        data |= self._conc_lk.dummy_data()
        data |= self._conc_rk.dummy_data()
        return data

    
    
class ConcCortMed(Module):
    """Concentration in kidney cortex and medulla"""
    _options = {
        'kinetics': set(pk_kidney.CM_PARAMETERS.keys()),
    }
    _default_state = {
        'kinetics': '7C'
    }
    def _inputs(self) -> set:
        imap = {'F_p':'F_p_ki'}
        inputs = {imap.get(i, i) for i in pk_kidney.CM_PARAMETERS[self._state['kinetics']]}
        inputs |= {'c_ar', 'T_ar', 'dt'}
        return inputs
    
    def _outputs(self) -> set:
        return {'tC', 'ci_ki', 'C_kc', 'C_km'}
    
    def _run(self, data: dict=None):
        imap = {'F_p_ki':'F_p'}
        pk = {imap.get(k, k): v for k, v in data.items() if k not in ['c_ar', 'T_ar']} 

        ci_k = flux_plug(data['c_ar'], T=data['T_ar'], dt=data['dt'])
        if self._state['kinetics'] == '7C':
            Ccor, Cmed = pk_kidney.conc_kidney_cm9(ci_k, **pk)

        tC = data['dt'] * np.arange(ci_k.size)
        results = {'tC':tC, 'ci_ki':ci_k, 'C_kc': Ccor, 'C_km': Cmed}
        
        return results

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, nt=5):
        data = self._default_data()
        data['c_ar'] *= np.ones(nt)
        return data


class ConcTissueX(Module):
    """Concentration in vascular-interstitial tissue.

    Args:
        kinetics (str, optional): Tracer-kinetic model.
        params (dict, optional): override parameter defaults.
    """
    _options = {
        'kinetics': set(pk_tissue.CONC_PARAMETERS.keys())
    }
    _default_state = {
        'kinetics': '2CX', 
    }
    def _run(self, data: dict=None):
        func = 'conc_tissue_' + self._state['kinetics'].lower()   
        conc = getattr(pk_tissue, func)  

        px = {k: v for k, v in data.items() if k not in ['c_ar','T_ar']}
        ci = flux_plug(data['c_ar'], T=data['T_ar'], dt=data['dt'])
        C = conc(ci, **px)
        tC = data['dt'] * np.arange(data['c_ar'].size)

        return {'tC':tC, 'ci':ci, 'C': C}

    def _inputs(self) -> set:
        model = self._state['kinetics']
        inputs = set(pk_tissue.CONC_PARAMETERS[model])
        inputs |= {'c_ar', 'T_ar', 'dt'}
        return inputs
    
    def _outputs(self) -> set:
        return {'tC', 'ci', 'C'}

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, nt=5):
        data = self._default_data()
        data['c_ar'] *= np.ones(nt)
        return data


class ConcTissueLS(Module):
    """Concentration in a linear and stationary tissue tissue.
    """
    def _run(self, data: dict=None, **kwargs):
        C = pk_ls.conc_ls(data['ci'], data['irf'], data['dt'])
        tC = data['dt'] * np.arange(data['ci'].size)
        return {'tC':tC, 'C': C.reshape(1, -1)}

    def _inputs(self) -> set:
        return {'ci', 'irf', 'dt'}
    
    def _outputs(self) -> set:
        return {'tC', 'C'}

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, nt=5):
        data = self._default_data()
        data['ci'] *= np.ones(nt)
        data['irf'] *= np.ones(nt)
        return data