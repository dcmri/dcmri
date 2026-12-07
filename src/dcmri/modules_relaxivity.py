import numpy as np

from dcmri.core.quantity import quantity_data
from dcmri.core.module import Module, InvalidState
from dcmri.core.sequences import get_sequence
from dcmri.functions_relaxivity import relax_t2s


def div(C, v):
    if v==0:
        return C * 0 # In this case the result does not matter
    else:
        return C / v

# +--------------------------------------------------------------------------------------------------+
# |                                     R1 - all configs (n = 1)                                     |
# +---------------+------------------------------------------------------------------------+---------+
# | Key           | Values                                                                 | Default |
# +---------------+------------------------------------------------------------------------+---------+
# | t1_relaxation | lin                                                                    | lin     |
# +--------------------------------------------------------------------------------------------------+

# +------------------------------------------------------------------------------------------------------------------+
# |                                             R1 - all inputs (n = 4)                                              |
# +-----+----------+----------------------------------------+-----------------+-------+--------------+-------+-------+
# | Key | Unit     | Name                                   | Group           | Init  | Bounds       | DICOM | OSIPI |
# +-----+----------+----------------------------------------+-----------------+-------+--------------+-------+-------+
# | C   | mmol/cm3 | tissue concentration                   | Indicator       | 0.005 | (0, 1)       |       |       |
# +-----+----------+----------------------------------------+-----------------+-------+--------------+-------+-------+
# | R1b | Hz       | precontrast tissue R1                  | Electromagnetic | 0.65  | (0, 5)       |       |       |
# | r1  | Hz/M     | longitudinal contrast agent relaxivity | Electromagnetic | 3500  | (0, 10000.0) |       |       |
# +-----+----------+----------------------------------------+-----------------+-------+--------------+-------+-------+
# | RM  |          | relaxivity mapping                     | Physiological   |       |              |       |       |
# +------------------------------------------------------------------------------------------------------------------+

# +--------------------------------------------------------------------------+
# |                         R1 - all outputs (n = 1)                         |
# +-----+------+-----------+-----------------+------+--------+-------+-------+
# | Key | Unit | Name      | Group           | Init | Bounds | DICOM | OSIPI |
# +-----+------+-----------+-----------------+------+--------+-------+-------+
# | R1  | Hz   | tissue R1 | Electromagnetic | 0.65 | (0, 5) |       |       |
# +--------------------------------------------------------------------------+

class R1(Module):
    _options = {
        't1_relaxation': {'lin'},
    }
    _default_state = {
        't1_relaxation': 'lin',
    }
    def _run(self, p: dict=None) -> dict:
  
        # Input dimensions
        # conc (nc, nt), R1b (nc), RM (nc, nc),r1 (nc, )
        # or
        # conc (nt, ), R1b (scalar), RM (scalar), r1 (scalar)
        # or
        # conc (scalar, ), R1b (scalar), RM (scalar), r1 (scalar)

        # Output dimensions
        # R1 (nc, nt)

        if self._state['t1_relaxation'] == 'lin':
            # Note if C is 1D it is interpreted as a time array. 
            # A concentration of nc compartments at 1 time point needs to be passed as a 2D array with shape (nc, 1)
            C = np.atleast_1d(np.asarray(p['C'], dtype=float))
            if C.ndim == 1:
                C = C[None, :]                      # (nt,) or (1,) -> (1, nt)
        
            RM = np.atleast_2d(p['RM'])                              # scalar -> (1, 1)

            nc = C.shape[0]
            nw = RM.shape[0]

            r1 = np.broadcast_to(np.atleast_1d(p['r1']), (nc,))     # scalar or (nc,)
            R1b = np.broadcast_to(np.atleast_1d(p['R1b']), (nw,))   # scalar or (nw,)

            R1 = R1b[:, None] + RM @ (r1[:, None] * C)               # (nc, nt)

        # if self._state['t1_relaxation'] == 'lin':
        #     R1b = np.array(p['R1b'])
        #     RM = np.array(p['RM'])
        #     r1 = np.array(p['r1'])
        #     C = np.array(p['C'])

        #     if C.ndim == 2:
        #         R1 = R1b[:, None] + RM @ (r1[:, None] * C)
        #     else:
        #         R1 = R1b + r1 * C # RM=1 in this case
        #         R1 = R1.reshape(1, -1)

        return {'R1': R1}
    
    def _inputs(self) -> set:
        inputs = {'C'} 
        if self._state['t1_relaxation'] == 'lin':
            inputs |= {'R1b', 'RM', 'r1'}
        return inputs
    
    def _outputs(self) -> set:
        return {'R1'}

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nc=2, nt=5):
        data = self._default_data()
        data |= {
            'C': np.ones((nc, nt)), 
            'R1b': np.ones(nc), 
            'r1': 1e3 * np.ones(nc), 
            'RM': np.eye(nc),

            # 'vw': np.ones(nc) / nc, 
            # 'wx': [[0]],
        }
        return data


# +--------------------------------------------------------------------------------------------------+
# |                                     R2 - all configs (n = 1)                                     |
# +---------------+------------------------------------------------------------------------+---------+
# | Key           | Values                                                                 | Default |
# +---------------+------------------------------------------------------------------------+---------+
# | t2_relaxation | lin                                                                    | lin     |
# +--------------------------------------------------------------------------------------------------+

# +----------------------------------------------------------------------------------------------------------------+
# |                                            R2 - all inputs (n = 4)                                             |
# +-----+----------+--------------------------------------+-----------------+-------+--------------+-------+-------+
# | Key | Unit     | Name                                 | Group           | Init  | Bounds       | DICOM | OSIPI |
# +-----+----------+--------------------------------------+-----------------+-------+--------------+-------+-------+
# | C   | mmol/cm3 | tissue concentration                 | Indicator       | 0.005 | (0, 1)       |       |       |
# +-----+----------+--------------------------------------+-----------------+-------+--------------+-------+-------+
# | R2b | Hz       | precontrast tissue R2                | Electromagnetic | 20    | (0, 100)     |       |       |
# | r2  | Hz/M     | transverse contrast agent relaxivity | Electromagnetic | 4000  | (0, 10000.0) |       |       |
# +-----+----------+--------------------------------------+-----------------+-------+--------------+-------+-------+
# | RM  |          | relaxivity mapping                   | Physiological   |       |              |       |       |
# +----------------------------------------------------------------------------------------------------------------+

# +--------------------------------------------------------------------------+
# |                         R2 - all outputs (n = 1)                         |
# +-----+------+-----------+-----------------+------+--------+-------+-------+
# | Key | Unit | Name      | Group           | Init | Bounds | DICOM | OSIPI |
# +-----+------+-----------+-----------------+------+--------+-------+-------+
# | R2  | Hz   | tissue R2 | Electromagnetic | 2.0  | (0, 5) |       |       |
# +--------------------------------------------------------------------------+

class R2(Module):
    _options = {
        't2_relaxation': {'lin'},
    }
    _default_state = {
        't2_relaxation': 'lin',
    }
    def _run(self, p: dict=None) -> dict:

        # Input dimensions
        # conc (nc, nt), R2b (nc), RM (nc, nc),r2 (nc, )
        # or
        # conc (nt, ), R2b (scalar), RM (scalar), r2 (scalar)

        # Output dimensions
        # R2 (nc, nt)

        if self._state['t2_relaxation'] == 'lin':
            # Note if C is 1D it is interpreted as a time array. 
            # A concentration of nc compartments at 1 time point needs to be passed as a 2D array with shape (nc, 1)
            C = np.atleast_1d(np.asarray(p['C'], dtype=float))
            if C.ndim == 1:
                C = C[None, :]                      # (nt,) or (1,) -> (1, nt)
            nc = C.shape[0]

            RM = np.atleast_2d(p['RM'])                              # scalar -> (1, 1)

            nc = C.shape[0]
            nw = RM.shape[0]

            r2 = np.broadcast_to(np.atleast_1d(p['r2']), (nc,))     # scalar or (nc,)
            R2b = np.broadcast_to(np.atleast_1d(p['R2b']), (nw,))   # scalar or (nw,)

            R2 = R2b[:, None] + RM @ (r2[:, None] * C)               # (nc, nt)

            # R2b = np.broadcast_to(np.atleast_1d(p['R2b']), (nc,))   # scalar or (nc,)
            # r2 = np.broadcast_to(np.atleast_1d(p['r2']), (nc,))     # scalar or (nc,)
            # RM = np.atleast_2d(p['RM'])                              # scalar -> (1, 1)
            # if RM.shape != (nc, nc):
            #     raise ValueError(f"RM must have shape ({nc}, {nc}), got {RM.shape}")

            # R2 = R2b[:, None] + RM @ (r2[:, None] * C)               # (nc, nt)

        # if self._state['t2_relaxation'] == 'lin':
        #     R2b = np.array(p['R2b'])
        #     RM = np.array(p['RM'])
        #     r2 = np.array(p['r2'])
        #     C = np.array(p['C'])

        #     if C.ndim == 2:
        #         R2 = R2b[:, None] + RM @ (r2[:, None] * C)
        #     else:
        #         R2 = R2b + r2 * C # RM=1 in this case
        #         R2 = R2.reshape(1, -1)

        return {'R2': R2}

    def _inputs(self) -> set:
        inputs = {'C'} 
        if self._state['t2_relaxation'] == 'lin':
            inputs |= {'R2b', 'RM', 'r2'}
        return inputs
    
    def _outputs(self) -> set:
        return {'R2'}

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nc=2, nt=5):
        data = self._default_data()
        data |= {
            'C': np.ones((nc, nt)), 
            'R2b': np.ones(nc), 
            'r2': 1e3 * np.ones(nc), 
            'RM': np.eye(nc),

            # 'wx': [[0]],
            # 'vw': np.ones(nc) / nc, 
        }
        return data

# +--------------------------------------------------------------------------------------------------+
# |                                    R2s - all configs (n = 1)                                     |
# +----------------+-----------------------------------------------------------------------+---------+
# | Key            | Values                                                                | Default |
# +----------------+-----------------------------------------------------------------------+---------+
# | t2s_relaxation | leakage, lin, quad                                                    | lin     |
# +--------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                            R2s - all inputs (n = 7)                                                           |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | Key  | Unit     | Name                                                              | Group           | Init  | Bounds        | DICOM | OSIPI |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | C    | mmol/cm3 | tissue concentration                                              | Indicator       | 0.005 | (0, 1)        |       |       |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | R2sb | Hz       | precontrast tissue R2*                                            | Electromagnetic | 20    | (0, 100)      |       |       |
# | r2s  | Hz/M     | transverse contrast agent relaxivity                              | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# | r2se | Hz/M     | extravascular, extracellular transverse contrast agent relaxivity | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# | r2sq | Hz/M^2   | quadratic transverse contrast agent relaxivity                    | Electromagnetic | 1000  | (0, 10000.0)  |       |       |
# | r2sv | Hz/M     | vascular transverse contrast agent relaxivity                     | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | v    | mL/cm3   | volume fraction                                                   | Physiological   | 1     | (0, 1)        |       |       |
# +-----------------------------------------------------------------------------------------------------------------------------------------------+

# +---------------------------------------------------------------------------+
# |                         R2s - all outputs (n = 1)                         |
# +-----+------+------------+-----------------+------+--------+-------+-------+
# | Key | Unit | Name       | Group           | Init | Bounds | DICOM | OSIPI |
# +-----+------+------------+-----------------+------+--------+-------+-------+
# | R2s | Hz   | tissue R2* | Electromagnetic | 20   | (0, 5) |       |       |
# +---------------------------------------------------------------------------+


class R2s(Module): 
    _options = {
        't2s_relaxation': {'lin', 'quad', 'leakage'},
    }
    _default_state = {
        't2s_relaxation': 'lin', 
    }
    def _run(self, p: dict=None) -> dict:
        t2r = self._state['t2s_relaxation']
        # Input dimensions
        # conc (nc, nt), R2sb (nc), r2s (nc, )
        # or
        # conc (nt, ), R2sb (scalar), r2s (scalar)
        # or
        # conc (scalar, ), R2sb (scalar), r2s (scalar)

        # Output dim always (nt,)

        def _conc_2d(C):
            """Return concentrations as (nc, nt): (nt,) or scalar becomes (1, nt)."""
            C = np.atleast_1d(np.asarray(C, dtype=float))
            return C[None, :] if C.ndim == 1 else C

        # Input dimensions
        # C (nc, nt)  or  C (nt,)  or  C scalar   (the last two are treated as nc=1)
        # Output dim always (nt,)

        C = _conc_2d(p['C'])    # (nc, nt)

        if t2r in ('lin', 'quad'):
            Csum = C.sum(axis=0)    # (nt,)
            if t2r == 'lin':
                R2s = relax_t2s(Csum, p['R2sb'], p['r2s'], model='lin')
            else:
                R2s = relax_t2s(Csum, p['R2sb'], p['r2s'], p['r2sq'], model='quad')

        elif t2r == 'leakage':
            if C.shape[0] != 2:
                raise ValueError(
                    f"t2_relaxation='leakage' needs 2 compartments, got C with shape {C.shape}"
                )
            c = np.array([
                div(C[0], p['v'][0]),
                div(C[1], p['v'][1]),
            ])    # (2, nt)
            R2s = relax_t2s(c, p['R2sb'], r2s_vasc=p['r2sv'], r2s_ees=p['r2se'], model='leakage')

        return {'R2s': R2s}

        # if t2r == 'lin':
        #     C = p['C'].sum(axis=0)
        #     R2s = relax_t2s(C, p['R2sb'], p['r2s'], model='lin')

        # elif t2r == 'quad':
        #     C = p['C'].sum(axis=0)
        #     R2s = relax_t2s(C, p['R2sb'], p['r2s'], p['r2sq'] , model='quad')
        
        # elif t2r == 'leakage':
        #     c = np.array([
        #         div(p['C'][0], p['v'][0]), 
        #         div(p['C'][1], p['v'][1]),
        #     ])
        #     R2s = relax_t2s(c, p['R2sb'], r2s_vasc=p['r2sv'], r2s_ees=p['r2se'] , model='leakage')

        # return {'R2s': R2s}

    def _inputs(self) -> set:
        if self._state['t2s_relaxation'] == 'lin':
            inputs = {'C', 'R2sb', 'r2s'}
        if self._state['t2s_relaxation'] == 'quad':
            inputs = {'C', 'R2sb', 'r2s', 'r2sq'}
        if self._state['t2s_relaxation'] == 'leakage':
            inputs = {'C', 'v', 'R2sb', 'r2sv', 'r2se'} 
        return inputs
    
    def _outputs(self) -> set:
        return {'R2s'}

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, nc=2, nt=5):
        data = self._default_data()
        data |= {
            'v': np.ones(nc) / nc, 
            'C': np.ones((nc, nt)), 
        }
        return data

 
# +--------------------------------------------------------------------------------------------------+
# |                                   Relax - all configs (n = 3)                                    |
# +----------------+-----------------------------------------------------------------------+---------+
# | Key            | Values                                                                | Default |
# +----------------+-----------------------------------------------------------------------+---------+
# | t1_relaxation  | None, lin                                                             | lin     |
# | t2_relaxation  | None, lin                                                             | None    |
# | t2s_relaxation | None, leakage, lin, quad                                              | lin     |
# +--------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                          Relax - all inputs (n = 12)                                                          |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | Key  | Unit     | Name                                                              | Group           | Init  | Bounds        | DICOM | OSIPI |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | C    | mmol/cm3 | tissue concentration                                              | Indicator       | 0.005 | (0, 1)        |       |       |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | R1b  | Hz       | precontrast tissue R1                                             | Electromagnetic | 0.65  | (0, 5)        |       |       |
# | R2b  | Hz       | precontrast tissue R2                                             | Electromagnetic | 20    | (0, 100)      |       |       |
# | R2sb | Hz       | precontrast tissue R2*                                            | Electromagnetic | 20    | (0, 100)      |       |       |
# | r1   | Hz/M     | longitudinal contrast agent relaxivity                            | Electromagnetic | 3500  | (0, 10000.0)  |       |       |
# | r2   | Hz/M     | transverse contrast agent relaxivity                              | Electromagnetic | 4000  | (0, 10000.0)  |       |       |
# | r2s  | Hz/M     | transverse contrast agent relaxivity                              | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# | r2se | Hz/M     | extravascular, extracellular transverse contrast agent relaxivity | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# | r2sq | Hz/M^2   | quadratic transverse contrast agent relaxivity                    | Electromagnetic | 1000  | (0, 10000.0)  |       |       |
# | r2sv | Hz/M     | vascular transverse contrast agent relaxivity                     | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | RM   |          | relaxivity mapping                                                | Physiological   |       |               |       |       |
# | v    | mL/cm3   | volume fraction                                                   | Physiological   | 1     | (0, 1)        |       |       |
# +-----------------------------------------------------------------------------------------------------------------------------------------------+

# +---------------------------------------------------------------------------+
# |                        Relax - all outputs (n = 3)                        |
# +-----+------+------------+-----------------+------+--------+-------+-------+
# | Key | Unit | Name       | Group           | Init | Bounds | DICOM | OSIPI |
# +-----+------+------------+-----------------+------+--------+-------+-------+
# | R1  | Hz   | tissue R1  | Electromagnetic | 0.65 | (0, 5) |       |       |
# | R2  | Hz   | tissue R2  | Electromagnetic | 2.0  | (0, 5) |       |       |
# | R2s | Hz   | tissue R2* | Electromagnetic | 20   | (0, 5) |       |       |
# +---------------------------------------------------------------------------+

class Relax(Module):
    _options = {
        't1_relaxation': {None} | R1._options['t1_relaxation'],
        't2_relaxation': {None} | R2._options['t2_relaxation'],
        't2s_relaxation': {None} | R2s._options['t2s_relaxation'],
    }
    _default_state = {
        't1_relaxation': 'lin',
        't2_relaxation': 'lin', 
        't2s_relaxation': 'lin',
    }
    def _init(self):
        self._R1 = R1()
        self._R2 = R2()
        self._R2s = R2s()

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

        if state['t1_relaxation'] is not None:
            self._R1.set(state)
        if state['t2_relaxation'] is not None:
            self._R2.set(state)
        if state['t2s_relaxation'] is not None:
            self._R2s.set(state)

    def _inputs(self) -> set:
        inputs = set()
        if self._state['t1_relaxation'] is not None:
            inputs |= self._R1.inputs
        if self._state['t2_relaxation'] is not None:
            inputs |= self._R2.inputs
        if self._state['t2s_relaxation'] is not None:
            inputs |= self._R2s.inputs
        return inputs
    
    def _outputs(self) -> set:
        outputs = set()
        if self._state['t1_relaxation'] is not None:
            outputs |= self._R1.outputs
        if self._state['t2_relaxation'] is not None:
            outputs |= self._R2.outputs
        if self._state['t2s_relaxation'] is not None:
            outputs |= self._R2s.outputs
        return outputs
    
    def _run(self, p: dict=None) -> dict:
        R_arr = {}
        if self._state['t1_relaxation']:
            R_arr |= self._R1.run(p)
        if self._state['t2_relaxation']:
            R_arr |= self._R2.run(p)
        if self._state['t2s_relaxation']:
            R_arr |= self._R2s.run(p)

        return R_arr

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nc=2, nt=5):
        data = self._default_data()
        if self._state['t1_relaxation']:
            data |= self._R1.dummy_data(nc, nt)
        if self._state['t2_relaxation']:
            data |= self._R2.dummy_data(nc, nt)
        if self._state['t2s_relaxation']:
            data |= self._R2s.dummy_data(nc, nt)
        return data


# +--------------------------------------------------------------------------------------------------+
# |                                ConcToRelax - all configs (n = 4)                                 |
# +----------------+-----------------------------------------------------------------------+---------+
# | Key            | Values                                                                | Default |
# +----------------+-----------------------------------------------------------------------+---------+
# | t1_relaxation  | None, lin                                                             | lin     |
# | t2_relaxation  | None, lin                                                             | None    |
# | t2s_relaxation | None, leakage, lin, quad                                              | lin     |
# | inflow         | inlet, none, pool                                                     | none    |
# +--------------------------------------------------------------------------------------------------+

# +-----------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                       ConcToRelax - all inputs (n = 16)                                                       |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | Key  | Unit     | Name                                                              | Group           | Init  | Bounds        | DICOM | OSIPI |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | C    | mmol/cm3 | tissue concentration                                              | Indicator       | 0.005 | (0, 1)        |       |       |
# | ci   | mmol/mL  | inlet concentration                                               | Indicator       | 0.005 |               |       |       |
# | tC   | sec      | concentration time points                                         | Indicator       | 0.0   |               |       |       |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | R1b  | Hz       | precontrast tissue R1                                             | Electromagnetic | 0.65  | (0, 5)        |       |       |
# | R1ib | Hz       | precontrast inlet R1                                              | Electromagnetic | 0.65  | (0, 5)        |       |       |
# | R2b  | Hz       | precontrast tissue R2                                             | Electromagnetic | 20    | (0, 100)      |       |       |
# | R2sb | Hz       | precontrast tissue R2*                                            | Electromagnetic | 20    | (0, 100)      |       |       |
# | r1   | Hz/M     | longitudinal contrast agent relaxivity                            | Electromagnetic | 3500  | (0, 10000.0)  |       |       |
# | r1i  | Hz/M     | inlet longitudinal contrast agent relaxivity                      | Electromagnetic | 3500  | (0, 10000.0)  |       |       |
# | r2   | Hz/M     | transverse contrast agent relaxivity                              | Electromagnetic | 4000  | (0, 10000.0)  |       |       |
# | r2s  | Hz/M     | transverse contrast agent relaxivity                              | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# | r2se | Hz/M     | extravascular, extracellular transverse contrast agent relaxivity | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# | r2sq | Hz/M^2   | quadratic transverse contrast agent relaxivity                    | Electromagnetic | 1000  | (0, 10000.0)  |       |       |
# | r2sv | Hz/M     | vascular transverse contrast agent relaxivity                     | Electromagnetic | 20000 | (0, 100000.0) |       |       |
# +------+----------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-------+
# | RM   |          | relaxivity mapping                                                | Physiological   |       |               |       |       |
# | v    | mL/cm3   | volume fraction                                                   | Physiological   | 1     | (0, 1)        |       |       |
# +-----------------------------------------------------------------------------------------------------------------------------------------------+

# +--------------------------------------------------------------------------------------------+
# |                             ConcToRelax - all outputs (n = 5)                              |
# +-----+------+-----------------------------+-----------------+------+--------+-------+-------+
# | Key | Unit | Name                        | Group           | Init | Bounds | DICOM | OSIPI |
# +-----+------+-----------------------------+-----------------+------+--------+-------+-------+
# | R1  | Hz   | tissue R1                   | Electromagnetic | 0.65 | (0, 5) |       |       |
# | R1i | Hz   | inlet R1                    | Electromagnetic | 0.65 | (0, 5) |       |       |
# | R2  | Hz   | tissue R2                   | Electromagnetic | 2.0  | (0, 5) |       |       |
# | R2s | Hz   | tissue R2*                  | Electromagnetic | 20   | (0, 5) |       |       |
# | tR  | sec  | relaxation rate time points | Electromagnetic | 0.0  |        |       |       |
# +--------------------------------------------------------------------------------------------+

class ConcToRelax(Module): 
    _options = Relax._options | {
        'inflow': {'none', 'pool', 'inlet'},
    }
    _default_state = Relax._default_state | {'inflow': 'none'} 

    def _init(self):
        self._relax_tissue = Relax()

    def _set(self, state, sequence=None):
        self._relax_tissue.set(state, sequence=sequence)

        if state['inflow'] == 'pool': 
            if state['t1_relaxation'] is None:
                raise InvalidState(f"Inflow from a blood pool is only available for T1-weighted sequences.")
            
            self._relax_inlets = R1().map( 
                imap = {'C':'ci', 'RM':'RMi', 'R1b':'R1ib', 'r1':'r1i'},
                omap = {'R1':'R1i'},
            ).set(state)  
        
    def _run(self, p: dict=None) -> dict:
        p |= self._relax_tissue.run(p)
        if self._state['inflow'] == 'pool':
            p['RMi'] = np.eye(len(p['r1i']))
            p |= self._relax_inlets.run(p)  
        p['tR'] = p['tC']
        return p

    def _inputs(self) -> set:
        inputs = self._relax_tissue.inputs
        if self._state['inflow'] == 'pool':
            inputs |= self._relax_inlets.inputs
            inputs -= {'RMi'}
        inputs |= {'tC'}
        return inputs 
   
    def _outputs(self) -> set:
        outputs = self._relax_tissue.outputs 
        if self._state['inflow'] == 'pool':
            outputs |= self._relax_inlets.outputs 
        outputs |= {'tR'}
        return outputs

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nc=2, nt=5): 
        data = self._default_data()
        data |= {
            'C': np.ones((nc, nt)),
            'ci': np.ones((nc, nt)),
            'tC': np.arange(nt),
            'R1b': np.ones(nc),
            'R1ib': np.ones(nc),
            'R2b': np.ones(nc),
            'r1': np.ones(nc),
            'r1i': np.ones(nc),
            'r2': np.ones(nc),
            'RM': np.eye(nc),
            'v': np.ones(nc) / nc,
        } 
        return data