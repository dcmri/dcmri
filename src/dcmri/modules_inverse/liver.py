from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from dcmri.core.module import Module
from dcmri.core.quantity import Qty, quantity_data, update_bounds
from dcmri.functions_utils.fit import train_brute

from dcmri.modules_tissues.liver import KineticsLiver
from dcmri.modules_forward.liver import Liver as ForwardModel

options = deepcopy(ForwardModel._options) 
default_state = deepcopy(ForwardModel._default_state) | {'calibrate': True}

# TODO: Signal to Conc conversion for measured inputs

class InverseLiver(Module):
    _options = options
    _default_state = default_state

    def _init(self):
        self._dpars = KineticsLiver().map(smap={'kinetics':'liver'}).set({'whole_body': True})
        self._forward = ForwardModel()

    def _set(self, state:dict=None):
        self._dpars.set(state)
        self._forward.set(state)

    def _predict(self, p):
        pred = self._forward.run(p)
        return pred['S_li'][:, :, :len(p['tS_li'])].reshape(-1)

    def _preproc(self, p):
        # Reshape signal if needed
        if p['S_li'].ndim == 1:
            p['S_li'] = p['S_li'].reshape(1, 1, -1)

        # Set calibration signal
        if self._state['calibrate']:
            p['Scal_li'] = p['S_li'][..., :p['nb']]
            p['iScal_li'] = np.arange(p['nb'])

    def _pfree(self):
        inputs = self._forward.inputs
        pfree = {p for p in inputs if Qty(p).group=='physiological'}
        if not self._state['calibrate']:
            pfree |= {'S0_li'}
        return {p: Qty(p).bounds for p in pfree}

    def _pder(self, p, popt):
        data = p | popt
        p = {k: v for k, v in data.items() if Qty(k).group in ['physiological', 'whole-body']}
        p |= self._dpars.run(p)
        return p | popt

    def _run(self, p: dict=None, **kwargs) -> dict:
        self._preproc(p)

        # Initialize pfree if needed
        if p['pfree'] is None:
            p['pfree'] = self._pfree() 
        p['pfree'] = update_bounds(p['pfree'], value=p, all=False)

        # Compute inverse
        signal = p['S_li']
        output = train_brute(self._predict, signal, p, p['pfree'], **kwargs)
        output['pars'] = self._pder(p, output['popt'])

        return output

    def _inputs(self) -> set:
        inputs = self._forward.inputs
        if self._state['calibrate']:
            inputs |= {'nb'}
            inputs -= {'Scal_li', 'iScal_li'}
        inputs |= {'tS_li', 'S_li', 'pfree'}
        return inputs  
    
    def _outputs(self) -> set:
        return {'popt', 'psdev', 'pcov', 'pars', 'loss'}

    def _data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, data: dict=None): 
        p = self._data()
        p |= self._forward.dummy_data()

        pred = self._forward.run(p)
        pfree = {'v_e_li': (0, 1), 'F_p_li': (0, 1)}
        p |= {
            'nb': 5,
            'pfree': {k: v for k, v in pfree.items() if k in self._inputs()},
            'tS_li': pred['tS_li'],
            'S_li': pred['S_li'],
        }
        return p if data is None else p | data

    def _plot(self, data: dict=None, results:dict=None,xlim:list=None, fname:str=None, show=True):
        p = data | results['pars']
        
        self._preproc(p)
        pred = self._forward.run(p)

        xlim = xlim or [np.amin(pred['tR_li']), np.amax(pred['tR_li'])]
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Signals Plot
        nt = len(p['tS_li'])
        ax0.set_title('MRI Signal Prediction')
        for i in range(p['S_li'].shape[0]):
            for j in range(p['S_li'].shape[1]):
                ax0.plot(pred['tS_li'][:nt] / 60, p['S_li'][i, j, :nt], 'o', color='cornflowerblue', label='Data')
                ax0.plot(pred['tS_li'][:nt] / 60, pred['S_li'][i, j, :nt], '-', linewidth=3, color='darkblue', label='Prediction')
                ax0.plot(pred['tS_li'][:nt] / 60, pred['S_li'][i, j, :nt], 'o', color='darkblue')
        ax0.set(xlabel='Time (min)', ylabel='Signal (a.u.)', xlim=np.array(xlim) / 60)
        ax0.legend()

        # Concentration Plot
        ax1.set_title('Concentration Reconstruction')
        if '1I' in self._state['kinetics']:
            ax1.plot(pred['tC_li'] / 60, 1000 * pred['ci_li_1i'], '-', linewidth=3, color='darkred', label='Input')
        if '2I' in self._state['kinetics']:
            ax1.plot(pred['tC_li'] / 60, 1000 * p['ci_li'][0], '-', linewidth=3, color='darkred', label='Arterial')
            ax1.plot(pred['tC_li'] / 60, 1000 * p['ci_li'][1], '-', linewidth=3, color='purple', label='Portal')
        ax1.plot(pred['tC_li'] / 60, 1000 * pred['C_li'][0,:], '-.', linewidth=3, color='darkblue', label='Extracellular')
        ax1.plot(pred['tC_li'] / 60, 1000 * pred['C_li'][1,:], '-', linewidth=3, color='green', label='Hepatocytes]')

        ax1.set(xlabel='Time (min)', ylabel='Concentration (mM)', xlim=np.array(xlim) / 60)
        ax1.legend()

        if fname: 
            plt.savefig(fname)
        if show: 
            plt.show()
        else: 
            plt.close()