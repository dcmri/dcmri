import numpy as np
from scipy.integrate import trapezoid

from dcmri.core.quantity import quantity_data
from dcmri.core.module import Module, InvalidState
from dcmri.functions_utils import const
from dcmri.functions_kinetics.functions_input import ca_injection
from dcmri.functions_kinetics.functions_blocks import flux_plug
import dcmri.functions_kinetics.functions_blocks as blocks
import dcmri.functions_kinetics.functions_tissue as pk_tissue


class Flux(Module):
    """Flux through an abritrary building block.
    """
    _options = {
        'block': set(blocks.FLUX_PARAMETERS.keys()),
    }
    _default_state = {
        'block': 'comp',
    }
    def _inputs(self) -> set:
        return set(blocks.FLUX_PARAMETERS[self._state['block']])
    
    def _outputs(self) -> set:
        return {'J'}
    
    def _run(self, data: dict=None) -> dict:
        model_func = getattr(blocks, f"flux_{self._state['block']}") 
        return {'J': model_func(**data)}

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nt=5, nc=2):
        data = self._default_data()
        data['J'] = np.ones(nt)
        data['h'] = [1]
        data['TT'] = [0, 1]
        if self._state['block'] in ['bicomp', 'plucom', '2cxm']:
            data['T'] = [1, 1]
        if self._state['block'] == 'ncomp':
            data['T'] = np.ones(nc)
            data['J'] = np.ones((nc, nt))
            data['E'] = np.ones((nc, nc))
        if self._state['block'] == 'nscomp':
            data['T'] = np.ones(nt)
        return data


    

class FluxInjection(Module):
    """Indicator flux injected"""

    _options = {
        'bolus': {'single', 'double', 'dual'},
        'bolus_dispersion': {None, 'comp', 'chain'},
    }
    _default_state = {
        'bolus': 'single',
        'bolus_dispersion': None,
    }
    def _init(self):
        self._disp = Flux().map(
            imap = {'T': 'Tb', 'D': 'Db'},
            omap = {'block': 'bolus_dispersion'},
        )
    def _set(self, state):
        if state['bolus_dispersion'] is not None:
            self._disp.set(state)

    def _inputs(self) -> set:
        inputs = {'tmax', 'dt', 'agent', 'weight'}
        if self._state['bolus'] == 'single':
            inputs |= {'dose', 'rate', 'BAT'}
        elif self._state['bolus'] == 'double':
            inputs |= {'dose_1', 'rate_1', 'BAT'}
            inputs |= {'dose_2', 'rate_2', 'bdel'}
        elif self._state['bolus'] == 'dual':
            inputs |= {'dose_1', 'rate_1', 'BAT_1'}
            inputs |= {'dose_2', 'rate_2', 'BAT_2'}
        if self._state['bolus_dispersion'] == 'comp':
            inputs |= {'Tb'}
        elif self._state['bolus_dispersion'] == 'chain':
            inputs |= {'Tb', 'Db'}
        return inputs
    
    def _outputs(self) -> set:
        return {'tC', 'Jinj'}

    def _run(self, p: dict=None) -> dict:
        t = np.arange(0, p['tmax'], p['dt'])
        conc = const.ca_conc(p['agent'])

        if self._state['bolus'] == 'single':
            p['J'] = ca_injection(
                t, p['weight'], conc, p['dose'], p['rate'], p['BAT']
            )

        elif self._state['bolus'] == 'double':
            J1 = ca_injection(
                t, p['weight'], conc, p['dose_1'], p['rate_1'], p['BAT']
            )
            J2 = ca_injection(
                t, p['weight'], conc, p['dose_2'], p['rate_2'], p['BAT'] + p['bdel']
            )
            p['J'] = J1 + J2
            
        elif self._state['bolus'] == 'dual':
            J1 = ca_injection(
                t, p['weight'], conc, p['dose_1'], p['rate_1'], p['BAT_1']
            )
            J2 = ca_injection(
                t, p['weight'], conc, p['dose_2'], p['rate_2'], p['BAT_2']
            )
            p['J'] = J1 + J2

        if self._state['bolus_dispersion'] is not None:
            p |= self._disp.run(p)

        return {'tC': t, 'Jinj': p['J']}

    def _default_data(self):
        return quantity_data(self._inputs())


class FluxTissueX(Module):
    """Flux out of vascular-interstitial tissue.

    Args:
        kinetics (str, optional): Tracer-kinetic model.
        params (dict, optional): override parameter defaults.
    """
    _options = {
        'kinetics': set(pk_tissue.FLUX_PARAMETERS.keys())
    }
    _default_state = {
        'kinetics': '2CX',
    }
    def _inputs(self) -> set:
        inputs = set(pk_tissue.FLUX_PARAMETERS[self._state['kinetics']])
        inputs |= {'T_ar', 'c_ar', 'dt'}
        return inputs
    
    def _outputs(self) -> set:
        return {'J'}

    def _run(self, p: dict=None) -> dict:
        ca = flux_plug(p['c_ar'], dt=p['dt'], T=p['T_ar'])
        p = {k: v for k, v in p.items() if k not in ['c_ar', 'T_ar']}

        flux = 'flux_tissue_' + self._state['kinetics'].lower()   
        model_func = getattr(pk_tissue, flux)  
        return {'J': model_func(ca, **p)}

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nt=5):
        data = self._default_data()
        data['c_ar'] *= np.ones(nt)
        return data


class FluxAorta(Module):
    """Whole-body model for indicator flux in the aorta.

    Args:
        heartlung (str, optional): Model for the heart-lung system. 
        organs (str, optional): Model for the systemic organs. 
        **params: override parameter defaults.
    """
    _options = {
        'organs': {'comp', '2cxm'},
        'heartlung': {None, 'plug', 'comp', 'pfcomp', 'chain'},
        'renal_arteries': {None, 'pass', 'comp', 'plug'},
        'kidneys': {None, 'pass', 'comp', 'plug', 'pfcomp', 'chain'},
        'liver': {None, 'pass', 'comp', 'plug'},
        'lagut': {None, 'pass', 'comp', 'plucom', 'pfcomp', 'chain'},
        'veins': {None, 'pass', 'comp', 'plug', 'pfcomp', 'chain'},
        'bolus': FluxInjection._options['bolus'],
        'bolus_dispersion': FluxInjection._options['bolus_dispersion'],
    }
    _default_state = {
        'organs': 'comp', 
        'heartlung': 'pfcomp', 
        'renal_arteries': None,
        'kidneys': None,
        'liver': None,
        'lagut': None,
        'veins': None,
        'bolus': FluxInjection._default_state['bolus'],
        'bolus_dispersion': FluxInjection._default_state['bolus_dispersion'],
    }
    def _set(self, state):
        self._injection = FluxInjection().set(state)
        self._organs = Flux().map(
            imap={'T':'T_or', 'E':'E_or'}, 
            smap={'block': 'organs'}
        ).set(state)

        if state['heartlung'] is not None:
            self._heartlung = Flux().map(
                imap={'T':'T_hl', 'D':'D_hl'}, 
                smap={'block': 'heartlung'}
            ).set(state)

        if state['kidneys'] is not None:
            if state['heartlung'] is None:
                raise InvalidState("A kidney component requires a heartlung component too.")
            self._lk = Flux().map(
                imap={'T':'T_p_lk', 'D':'D_lk'}, 
                smap={'block': 'kidneys'}
            ).set(state)
            self._rk = Flux().map(
                imap={'T':'T_p_rk', 'D':'D_rk'}, 
                smap={'block': 'kidneys'}
            ).set(state)

        if state['renal_arteries'] is not None:
            if state['kidneys'] is None:
                raise InvalidState("A renal artery component requires a renal component too.")
            self._ra_lk = Flux().map(
                imap={'T':'T_lka'}, 
                smap={'block': 'renal_arteries'}
            ).set(state)
            self._ra_rk = Flux().map(
                imap={'T':'T_rka'}, 
                smap={'block': 'renal_arteries'}
            ).set(state)

        if state['liver'] is not None:
            if state['heartlung'] is None:
                raise InvalidState("A liver component requires a heartlung component too.")
            self._liver = Flux().map(
                imap={'T':'T_e_li'}, 
                smap={'block': 'liver'}
            ).set(state)

        if state['lagut'] is not None:
            if state['liver'] is None:
                raise InvalidState("A liver artery and gut component requires a liver component too.")
            self._lagut = Flux().map(
                imap={'T':'T_lag', 'D':'D_lag', 'ffp':'ffa'}, 
                smap={'block': 'lagut'}
            ).set(state)

        if state['veins'] is not None:
            if state['heartlung'] is None:
                raise InvalidState("A veins component requires a heartlung component too.")
            self._veins = Flux().map(
                imap={'T':'T_vc', 'D':'D_vc'}, 
                smap={'block': 'veins'}
            ).set(state)

    def _inputs(self) -> set:
        inputs = set()

        if self._state['organs'] == '2cxm':
            inputs |= {'T_b_or', 'T_e_or'}
        else:
            inputs |= {'T_b_or'}

        inputs |= {'dt', 'dose_tolerance'}
        inputs |= self._injection.inputs
        inputs |= self._organs.inputs
        if self._state['heartlung'] is not None:
            inputs |= self._heartlung.inputs | {'vr_or'}
        if self._state['renal_arteries'] is not None:
            inputs |= self._ra_lk.inputs
            inputs |= self._ra_rk.inputs
        if self._state['kidneys'] is not None:
            inputs |= self._lk.inputs | {'vr_lk'}
            inputs |= self._rk.inputs | {'vr_rk'}
        if self._state['liver'] is not None:
            inputs |= self._liver.inputs | {'vr_li'}
        if self._state['lagut'] is not None:
            if self._state['lagut'] == 'plucom':
                inputs |= {'T_la', 'T_gu', 'ffa'}
            else:
                inputs |= self._lagut.inputs
        if self._state['veins'] is not None:
            inputs |= self._veins.inputs

        inputs -= {'J', 'T_or'} # derived
        return inputs
    
    def _outputs(self) -> set:
        outputs = {'tC', 'J_or', 'J_ao', 'J_vc'}
        if self._state['renal_arteries'] is not None:
            outputs |= {'J_lka', 'J_rka'}
        if self._state['kidneys'] is not None:
            outputs |= {'J_lk', 'J_rk'}
        if self._state['liver'] is not None:
            outputs |= {'J_li'}
        if self._state['lagut'] is not None:
            outputs |= {'J_lag'}
            if self._state['lagut']=='plucom':
                outputs |= {'J_la', 'J_pv'}
        return outputs 
    
    def _run(self, p: dict=None) -> dict:
        if self._state['organs'] == '2cxm':
            p['T_or'] = [p['T_b_or'], p['T_e_or']]
        else:
            p['T_or'] = p['T_b_or'] 

        if self._state['lagut'] == 'plucom':
            p['T_lag'] = [p['T_la'], p['T_gu']]

        max_it = 500

        p |= self._injection.run(p)
        J_vc = p['Jinj']

        if self._state['heartlung'] is None:
            p['J_or'] = self._organs.run(p | {'J': J_vc})['J']
            p['J_ao'] = p['J_or']
            p['J_vc'] = p['J_or']

        else:
            dose = trapezoid(J_vc, dx=p['dt'])
            min_dose = p['dose_tolerance'] * dose

            J_vc_total = J_vc
            it = 0
            while True:
                J_vc = self._propagate_J_vena(p, J_vc)['J_vc']
                J_vc_total += J_vc

                dose = trapezoid(J_vc, dx=p['dt'])
                if dose <= min_dose:
                    break

                it += 1
                if it > max_it:
                    break

            p |= self._propagate_J_vena(p, J_vc_total)

        return p

    def _propagate_J_vena(self, p, Jv):
        # Store all results along the way so they can be returned
        result = {}

        Ja = self._heartlung.run(p | {'J': Jv})['J']

        result['J_or'] = self._organs.run(p | {'J': Ja})['J']
        Jv = p['vr_or'] * result['J_or']

        if self._state['renal_arteries'] is not None:
            result['J_lka'] = self._ra_lk.run(p | {'J': Ja})['J']
            result['J_rka'] = self._ra_rk.run(p | {'J': Ja})['J']
        else:
            result['J_lka'] = Ja
            result['J_rka'] = Ja

        if self._state['kidneys'] is not None:
            result['J_lk'] = self._lk.run(p | {'J': result['J_lka']})['J']
            result['J_rk'] = self._rk.run(p | {'J': result['J_rka']})['J']
            Jv += p['vr_lk'] * result['J_lk']
            Jv += p['vr_rk'] * result['J_rk']

        if self._state['lagut'] is not None:
            Jlag = self._lagut.run(p | {'J': Ja})['J']
            if Jlag.ndim==2:
                result['J_lag'] = Jlag.sum(axis=0)
                result['J_la'] = Jlag[0]
                result['J_pv'] = Jlag[1]
            else:
                result['J_lag'] = Jlag
        else:
            result['J_lag'] = Ja

        if self._state['liver'] is not None:
            result['J_li'] = self._liver.run(p | {'J': result['J_lag']})['J']
            Jv += p['vr_li'] * result['J_li']

        if self._state['veins'] is not None:
            Jv = self._veins.run(p | {'J': Jv})['J']

        return result | {'J_ao': Ja, 'J_vc': Jv}

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self):
        data = self._default_data()

        E_ki = 0.100
        E_or = 0.025
        fCO_ki = 0.25
        fCO_li = 0.30
        fCO_or = 0.45

        if self._state['liver'] is None:
            fCO_or += fCO_li
        else:
            data['vr_li'] = fCO_li

        if self._state['kidneys'] is None:
            fCO_or += fCO_ki
            data['vr_or'] = (1 - E_or) * fCO_or
        else:
            vr_ki = (1 - E_ki) * fCO_ki
            data['vr_lk'] = vr_ki / 2
            data['vr_rk'] = vr_ki / 2
            data['vr_or'] = fCO_or

        return data
